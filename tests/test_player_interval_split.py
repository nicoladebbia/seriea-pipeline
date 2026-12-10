"""E3: per-half split of the player floor markets (2026-09-05)."""
import math

import pytest

from scripts.betting import player_predictions as pp


@pytest.fixture(autouse=True)
def _timing_shares_are_not_the_live_shot_tables(monkeypatch):
    monkeypatch.setattr(pp, "_HALF_SHARE_CACHE", {c: 0.5 for c in pp._RATE_COLS} | {"total_shots": 0.46})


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
    import pandas as pd
    monkeypatch.setattr(pp, "_get_floor_calibration", lambda pms: {})
    # twelve full matches each: A has three of everything a match, B one
    pms = pd.DataFrame({
        "player_id": [1] * 12 + [2] * 12, "player_name": ["A"] * 12 + ["B"] * 12, "team": ["T"] * 24,
        "opponent": ["U"] * 24, "date": pd.date_range("2025-01-01", periods=12).tolist() * 2,
        "minutes": [90.0] * 24, "is_starter": [True] * 24, "position": ["F"] * 24,
        **{c: ([3.0] * 12 + [1.0] * 12) for c in pp._RATE_COLS},
    })
    base_rates = {role: {k: {"F": 0.3, "_overall": 0.3} for k in pp.TARGETS} for role in (pp.STARTER, pp.SUB)}
    lineup = [{"player_name": "A", "player_id": 1, "position": "F", "is_starter": True},
              {"player_name": "B", "player_id": 2, "position": "F", "is_starter": True},
              {"player_name": "C", "player_id": 3, "position": "F", "is_starter": True}]
    res = pp.predict_match_players("T", "U", lineup, [], pms=pms, base_rates=base_rates)
    shares = [pl["markets"]["shots_o05"]["contribution_pct"] for pl in res["home_players"]]
    assert shares[2] is None and abs(shares[0] + shares[1] - 100.0) < 0.2 and shares[0] == 75.0
    assert res["home_players"][0]["markets"]["shots_o05"]["split"]["1h"] > 0
    assert res["home_players"][2]["markets"]["shots_o05"]["split"] is None


def _halves_frame():
    import pandas as pd
    cols = {f"{c}_p90_prior": 0.0 for c in pp._RATE_COLS}
    rows = []
    for season, mids in (("2022-2023", [1, 2]), ("2023-2024", [3, 4])):
        for mid in mids:
            for pid, rate, pos in ((10, 3.0, "F"), (11, 0.3, "D")):
                rows.append({**cols, "match_id": mid, "player_id": pid, "season": season, "is_starter": True,
                             "position": pos, "prior_n": 12, "min_prior": 85.0, "start_min_prior": 85.0,
                             "total_shots_p90_prior": rate, "shots_on_target_p90_prior": rate / 3})
    return pd.DataFrame(rows)


def test_validate_halves_grades_each_half_leak_free_and_gates_on_n(tmp_path):
    """Two starters with fixed priors, one train season and one test season: the
    per-half truth comes from the shot minutes, the rate to beat is the one of
    the player's position in the train season only, and n below the gate never
    passes."""
    import json

    import pandas as pd
    shots = pd.DataFrame({"match_id": ["3", "3", "4", "1", "2"], "player_id": [10, 10, 10, 10, 11],
                          "time": [10, 70, 20, 5, 80], "shot_type": ["save", "miss", "goal", "miss", "miss"]})
    out = tmp_path / "halves.json"
    res = pp.validate_halves("serie_a", test_seasons=("2023-2024",), pms=_halves_frame(), shots=shots, out_path=out,
                             shares={"total_shots": 0.461, "shots_on_target": 0.5}, min_test_rows=1)
    ph = res["per_half"]
    assert ph["shots_o05:1h"]["n"] == 4 and ph["shots_o05:1h"]["n_events"] == 2      # player 10 shot in 1H in both test matches
    assert ph["shots_o05:2h"]["n_events"] == 1 and ph["shots_o05:both"]["n_events"] == 1
    assert ph["shots_o05:1h"]["base_rate"] == 0.5
    # the rate to beat is the POSITION's in the train season: the forward shot in the
    # first half of one of his two matches (0.5), the defender in neither (0.0)
    assert ph["shots_o05:1h"]["brier_position"] == round(((0.5 - 1) ** 2 * 2 + 0.0 * 2) / 4, 5)
    assert all(not v["passed"] for v in ph.values())                                 # n=4 is below the 200 gate
    assert json.loads(out.read_text())["gate"]["shots_o05"]["passed"] is False


def test_a_match_the_shot_table_does_not_cover_is_not_a_match_without_shots(tmp_path):
    """The shot table starts two seasons after the player table. Those matches
    counted as "nobody shot" in the rate to beat."""
    import pandas as pd
    shots = pd.DataFrame({"match_id": ["3", "4", "1"], "player_id": [10, 10, 10],
                          "time": [10, 20, 5], "shot_type": ["save", "goal", "miss"]})       # nothing for match 2
    res = pp.validate_halves("serie_a", test_seasons=("2023-2024",), pms=_halves_frame(), shots=shots,
                             out_path=tmp_path / "halves.json", shares={"total_shots": 0.461, "shots_on_target": 0.5},
                             min_test_rows=1)
    # the forward's train rate is his one covered match (he shot in its first half): 1.0, not 0.5
    assert res["per_half"]["shots_o05:1h"]["brier_position"] == 0.0


def _priced_inputs():
    import pandas as pd

    # twelve full matches each: A has three of everything a match, B one
    pms = pd.DataFrame({
        "player_id": [1] * 12 + [2] * 12, "player_name": ["A"] * 12 + ["B"] * 12, "team": ["T"] * 24,
        "opponent": ["U"] * 24, "date": pd.date_range("2025-01-01", periods=12).tolist() * 2,
        "minutes": [90.0] * 24, "is_starter": [True] * 24, "position": ["F"] * 24,
        **{c: ([3.0] * 12 + [1.0] * 12) for c in pp._RATE_COLS},
    })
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
    rates, the calibration maps, the timing shares, the line-ups and ``as_of``
    are the ones it was priced from; each of them, changed, prices it again.
    A caller gets a copy of its own: the page writes its grades onto the rows."""
    import copy
    import json

    import pandas as pd

    maps: dict = {}
    monkeypatch.setattr(pp, "_get_floor_calibration", lambda pms: maps)
    pms, base_rates, lineup = _priced_inputs()
    calls: list = []
    real = pp.predict_player_markets

    def counted(*args, **kwargs):
        calls.append(kwargs.get("player_name"))
        return real(*args, **kwargs)

    monkeypatch.setattr(pp, "predict_player_markets", counted)
    # a played match's own tables (the frame's rows before its day), as the engine keeps them
    before_the_day = (copy.deepcopy(base_rates), {})
    monkeypatch.setattr(pp, "_engine_as_of", lambda pms, as_of: before_the_day)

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
    maps = {pp.STARTER: {}, pp.SUB: {}}
    assert price()[1] == 5, "other calibration maps"
    monkeypatch.setattr(pp, "_HALF_SHARE_CACHE", dict(pp._HALF_SHARE_CACHE))
    assert price()[1] == 5, "other timing shares"
    assert price()[1] == 0
    # a new frame (what a new player table becomes) keeps nothing of the old one
    assert price(frame=pms.copy())[1] == 5
    assert price()[1] == 5
