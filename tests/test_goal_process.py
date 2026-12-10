"""Goal-process simulator (design step 2): minute-resolved goal paths from which
every lead / time-interval market is read. Tests pin the data contract
(timeline bins, own-goal side, 0-0 matches kept), the simulator's invariants,
and that the SAME market functions grade a real path and a simulated one.
"""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.models import goal_process as gp


# ---------------------------------------------------------------- timeline --
def test_bin_of_maps_regular_and_stoppage_minutes():
    assert gp.bin_of(1, 0) == 0 and gp.bin_of(45, 0) == 44
    assert gp.bin_of(45, 3) == gp.BIN_1H_STOPPAGE            # 45+3'
    assert gp.bin_of(46, 0) == 46 and gp.bin_of(90, 0) == 90
    assert gp.bin_of(90, 5) == gp.BIN_2H_STOPPAGE            # 90+5'
    assert gp.N_BINS == 92 and gp.half_of_bin(gp.BIN_1H_STOPPAGE) == 1 and gp.half_of_bin(46) == 2


def _incidents():
    return pd.DataFrame({
        "match_id": [1, 1, 1, 2, 3, 3],
        "incident_type": ["goal", "goal", "card", "substitution", "goal", "goal"],
        "minute": [10, 45, 60, 70, 90, 12],
        "added_time": [0, 2, 0, 0, 4, 0],
        "is_home": [True, False, True, True, False, True],
        "goal_type": ["regular", "ownGoal", None, None, "penalty", "regular"],
    })


def _mapping():
    return pd.DataFrame({"match_id": ["2024-01-01_A_B", "2024-01-02_C_D", "2024-01-03_E_F"],
                         "sofascore_id": [1, 2, 3], "season": ["2023-2024"] * 3})


def test_timeline_keeps_goal_side_as_recorded_and_keeps_goalless_matches():
    tl, universe = gp.timeline_from_frames(_incidents(), _mapping())
    # own goal at 45+2 is credited to the side Sofascore recorded (verified 99.8% vs scores)
    og = tl[(tl.match_id == "2024-01-01_A_B") & (tl.minute == 45)].iloc[0]
    assert og.side == "away" and og.bin == gp.BIN_1H_STOPPAGE and og.half == 1
    assert set(universe) == {"2024-01-01_A_B", "2024-01-02_C_D", "2024-01-03_E_F"}  # match 2 had no goal
    assert (tl.match_id == "2024-01-02_C_D").sum() == 0
    assert tl.loc[tl.match_id == "2024-01-03_E_F", "bin"].tolist() == [gp.BIN_2H_STOPPAGE, 11]


def test_build_timeline_is_idempotent_and_watermarked(tmp_path, monkeypatch):
    inc_p, map_p, out_p = tmp_path / "inc.parquet", tmp_path / "map.parquet", tmp_path / "tl.parquet"
    _incidents().to_parquet(inc_p)
    _mapping().to_parquet(map_p)
    monkeypatch.setattr(gp, "INCIDENTS_PATH", inc_p)
    monkeypatch.setattr(gp, "MAPPING_PATH", map_p)
    monkeypatch.setattr(gp, "TIMELINE_PATH", out_p)
    tl1, rebuilt1 = gp.build_goal_timeline()
    tl2, rebuilt2 = gp.build_goal_timeline()
    assert rebuilt1 is True and rebuilt2 is False
    pd.testing.assert_frame_equal(tl1.reset_index(drop=True), tl2.reset_index(drop=True))
    # source moved → rebuild
    import os
    import time
    os.utime(inc_p, (time.time() + 5, time.time() + 5))
    _, rebuilt3 = gp.build_goal_timeline()
    assert rebuilt3 is True


def test_a_mapping_that_gains_a_match_rebuilds_the_timeline(tmp_path, monkeypatch):
    """The incidents were on disk all along; the mapping learned the match later."""
    import os
    import time

    inc_p, map_p, out_p = tmp_path / "inc.parquet", tmp_path / "map.parquet", tmp_path / "tl.parquet"
    _incidents().to_parquet(inc_p)
    _mapping().iloc[:1].to_parquet(map_p)  # only the first match is known
    monkeypatch.setattr(gp, "INCIDENTS_PATH", inc_p)
    monkeypatch.setattr(gp, "MAPPING_PATH", map_p)
    monkeypatch.setattr(gp, "TIMELINE_PATH", out_p)
    first, _ = gp.build_goal_timeline()
    assert set(first.match_id) == {"2024-01-01_A_B"}

    _mapping().to_parquet(map_p)
    os.utime(map_p, (time.time() + 5, time.time() + 5))
    second, rebuilt = gp.build_goal_timeline()
    assert rebuilt is True
    assert set(second.match_id) == {"2024-01-01_A_B", "2024-01-03_E_F"}
    _, again = gp.build_goal_timeline()
    assert again is False


def test_a_timeline_build_that_dies_leaves_the_files_it_found(tmp_path, monkeypatch):
    """The timeline and its universe are written beside their place and renamed
    together, the timeline (which holds the watermark) last. They were two
    plain writes, one after the other, while the settlement job reads the
    timeline every five minutes."""
    import os
    import time

    inc_p, map_p, out_p = tmp_path / "inc.parquet", tmp_path / "map.parquet", tmp_path / "tl.parquet"
    uni_p = tmp_path / "goal_timeline_universe.parquet"
    _incidents().to_parquet(inc_p)
    _mapping().iloc[:1].to_parquet(map_p)
    monkeypatch.setattr(gp, "INCIDENTS_PATH", inc_p)
    monkeypatch.setattr(gp, "MAPPING_PATH", map_p)
    monkeypatch.setattr(gp, "TIMELINE_PATH", out_p)
    gp.build_goal_timeline()
    before = (out_p.read_bytes(), uni_p.read_bytes())

    _mapping().to_parquet(map_p)
    os.utime(map_p, (time.time() + 5, time.time() + 5))
    real_write, written = pd.DataFrame.to_parquet, []

    def second_write_fails(frame, path, *args, **kwargs):
        written.append(str(path))
        if len(written) == 2:
            raise OSError("disk full")
        return real_write(frame, path, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", second_write_fails)
    with pytest.raises(OSError, match="disk full"):
        gp.build_goal_timeline()
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real_write)
    assert str(out_p) not in written and str(uni_p) not in written   # neither file is written in place
    assert (out_p.read_bytes(), uni_p.read_bytes()) == before
    assert sorted(f.name for f in tmp_path.iterdir()) == ["goal_timeline_universe.parquet", "inc.parquet", "map.parquet", "tl.parquet"]

    # the watermark is still the old one: the next call builds both again
    tl, rebuilt = gp.build_goal_timeline()
    assert rebuilt is True and set(tl.match_id) == {"2024-01-01_A_B", "2024-01-03_E_F"}
    assert set(pd.read_parquet(uni_p)["match_id"]) == {"2024-01-01_A_B", "2024-01-02_C_D", "2024-01-03_E_F"}


# ------------------------------------------------------------- paths/markets --
def test_real_path_and_market_outcomes():
    tl, _ = gp.timeline_from_frames(_incidents(), _mapping())
    paths = gp.paths_from_timeline(tl, ["2024-01-01_A_B"])
    assert paths["home_final"].tolist() == [1] and paths["away_final"].tolist() == [1]
    assert paths["ht_home"].tolist() == [1] and paths["ht_away"].tolist() == [1]  # 45+2 OG is 1st half
    assert paths["max_lead_home"].tolist() == [1] and paths["max_lead_away"].tolist() == [0]
    out = gp.market_outcomes(paths)
    assert out["vince_o_quasi_home_1"].tolist() == [1.0]   # led by 1 at some point
    assert out["vince_o_quasi_home_2"].tolist() == [0.0]
    assert out["home_win"].tolist() == [0.0] and out["draw"].tolist() == [1.0]
    assert out["goal_0_15"].tolist() == [1.0] and out["goal_76_90"].tolist() == [0.0]
    assert out["ht_home"].tolist() == [0.0] and out["ht_draw"].tolist() == [1.0]
    assert out["1h_btts"].tolist() == [1.0]                              # 1-1 at the break
    assert out["ht_dc_1x"].tolist() == [1.0] and out["ht_dc_x2"].tolist() == [1.0] and out["ht_dc_12"].tolist() == [0.0]


def test_simulator_invariants():
    prof = gp.default_profile()
    z = gp.simulate(0.0, 0.0, prof, n=500, seed=1)
    assert z["home_final"].sum() == 0 and z["away_final"].sum() == 0
    a = gp.simulate(1.5, 1.0, prof, n=2000, seed=7)
    b = gp.simulate(1.5, 1.0, prof, n=2000, seed=7)
    assert np.array_equal(a["home_final"], b["home_final"])
    p = gp.market_probs(a)
    assert p["vince_o_quasi_home_1"] >= p["home_win"] >= p["vince_o_quasi_home_2"] - 1e-9 or p["vince_o_quasi_home_1"] >= p["home_win"]
    assert abs(p["home_win"] + p["draw"] + p["away_win"] - 1) < 1e-9
    assert 1.3 < a["home_final"].mean() < 1.7 and 0.85 < a["away_final"].mean() < 1.15


def test_calibration_hits_the_served_over_2_5():
    prof = gp.default_profile()
    s = gp.simulate(1.14, 0.91, prof, n=20000, seed=3, p_over_2_5=0.392)
    assert abs(float((s["home_final"] + s["away_final"] >= 3).mean()) - 0.392) < 0.012
    # the profile total (2.65 default) is above what 0.392 implies, so k pulls DOWN and moves
    assert 0.5 < s["calibration_k"] < 1.0


def test_fit_profile_from_timeline_is_normalised():
    tl, universe = gp.timeline_from_frames(_incidents(), _mapping())
    prof = gp.fit_profile(tl, universe)
    assert abs(sum(prof["hazard"]) - 1.0) < 1e-9 and len(prof["hazard"]) == gp.N_BINS
    assert set(prof["state_mult"]) == {"home", "away"} and set(prof["state_mult"]["home"]) == {"trail", "level", "lead"}
    assert prof["state_mult"]["home"]["level"] == 1.0


def _models_on_file(tmp_path, monkeypatch, xg="xg-1", ou=None):
    """A model folder in tmp with the files the engine loads: the stand-in for
    data/models/universal. Returns what ``models_in_use`` must answer."""
    ou = {"2.5": "ou25-1"} if ou is None else ou
    xg_dir = tmp_path / "universal"
    ou_dir = xg_dir / "over_under"
    ou_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gp, "XG_DIR", xg_dir)
    monkeypatch.setattr(gp, "XG_METADATA", xg_dir / "xg_metadata.json")
    monkeypatch.setattr(gp, "OU_DIR", ou_dir)
    monkeypatch.setattr(gp, "BACKTEST_PATH", tmp_path / "backtest.json")
    monkeypatch.setattr(gp, "PROFILE_PATH", tmp_path / "no_profile.json")
    monkeypatch.setattr(gp, "MODEL_DIR", tmp_path)
    # no blend weights on file: every line is the classifier's own number
    monkeypatch.setattr("scripts.models.over_under_model.OU_BLEND_WEIGHTS", tmp_path / "ou_blend_weights.json")
    if xg:
        for name in gp.XG_MODELS:
            (xg_dir / name).write_bytes(b"model")
        (xg_dir / "xg_metadata.json").write_text(json.dumps({"trained_at": xg}))
    for line, stamp in ou.items():
        model, meta = gp._ou_files(float(line))
        model.write_bytes(b"model")
        meta.write_text(json.dumps({"line": float(line), "trained_at": stamp}))
    gp._SERVED_CACHE.clear()
    gp._GATE_CACHE.clear()
    return {"xg": xg, "ou": {str(float(k)): v for k, v in ou.items()},
            "ou_blend": {str(float(k)): 1.0 for k in ou}}


def _write_gate(gate: dict, inputs: dict, **more) -> None:
    gp.BACKTEST_PATH.write_text(json.dumps({"gate": gate, "inputs": inputs, "n_matches": 1520, **more}))
    gp._GATE_CACHE.clear()


def test_the_model_files_are_named_as_their_trainers_release_them():
    """The gate reads three metadata files by name; the names are the trainers'."""
    from scripts.models import over_under_model, train_over_under, train_xg

    assert gp.XG_METADATA.name == train_xg.METADATA_FILE
    assert set(gp.XG_MODELS) == set(train_xg.MODEL_FILES.values())
    assert gp.OU_DIR == train_over_under.OUTPUT_DIR and gp.XG_DIR == train_over_under.OUTPUT_DIR.parent
    assert gp.OU_LINES == over_under_model.TOTAL_FROM_LINES
    model, meta = gp._ou_files(2.5)
    assert (model.name, meta.name) == ("ou_2_5_catboost_latest.cbm", "ou_2_5_catboost_metadata.json")
    assert train_over_under.oof_path(gp.OU_DIR, "2_5").parent == meta.parent


def test_served_rows_take_tiers_from_the_live_backtest(tmp_path, monkeypatch):
    """Tier A only where backtest.json says the gate passed; complements inherit;
    1x2 finale and over 2.5 are never served from the simulator."""
    in_use = _models_on_file(tmp_path, monkeypatch)
    assert gp.models_in_use() == in_use
    _write_gate({"vince_o_quasi_home_1": {"passed": True, "skill": 0.06},
                 "goal_both_halves": {"passed": False, "skill": 0.007}}, in_use)
    rows = gp.served_rows(1.3, 1.1, 0.5, n=3000)
    by = {(r["bet_type"], r["selection"]): r for r in rows}
    assert by[("Vince o quasi", "Casa 1x sì")]["tier"] == "A"
    assert by[("Gol in entrambi i tempi", "Sì")]["tier"] == "B" and by[("Gol in entrambi i tempi", "No")]["tier"] == "B"
    assert abs(by[("Gol in entrambi i tempi", "Sì")]["probability_pct"] + by[("Gol in entrambi i tempi", "No")]["probability_pct"] - 100) < 0.11
    assert ("1x2 finale", "1") not in by and ("Under/over", "Over 2.5") not in by
    assert gp.served_rows(0, 1.1, 0.5) == []
    assert gp.gate_state()["status"] == "ok"


def test_a_gate_taken_on_other_models_gives_no_tier(tmp_path, monkeypatch):
    """The O/U model was released again after the gate was taken: the gate
    measured rows built from a model that is no longer served."""
    in_use = _models_on_file(tmp_path, monkeypatch)
    passed = {"vince_o_quasi_home_1": {"passed": True, "skill": 0.06}}
    _write_gate(passed, in_use)
    assert {r["tier"] for r in gp.served_rows(1.3, 1.1, 0.5, n=500) if r["key"] == "vince_o_quasi_home_1"} == {"A"}

    _, meta = gp._ou_files(2.5)
    meta.write_text(json.dumps({"line": 2.5, "trained_at": "ou25-2"}))
    gp._GATE_CACHE.clear()
    state = gp.gate_state()
    assert state["status"] == "other_models" and state["gate"] == {} and "ou25-2" in state["detail"]
    rows = gp.served_rows(1.3, 1.1, 0.5, n=500)
    assert rows and {r["tier"] for r in rows} == {"B"} and {r["skill"] for r in rows} == {None}

    # ... and a line that was not in use when the gate was taken is another row too
    _write_gate(passed, in_use)
    model, meta = gp._ou_files(1.5)
    model.write_bytes(b"model")
    meta.write_text(json.dumps({"line": 1.5, "trained_at": "ou15-1"}))
    (gp._ou_files(2.5)[1]).write_text(json.dumps({"line": 2.5, "trained_at": "ou25-1"}))
    gp._GATE_CACHE.clear()
    assert gp.gate_state()["status"] == "other_models"


def test_the_tier_is_read_at_every_call_not_kept_with_the_rows(tmp_path, monkeypatch):
    """The rows used to be cached whole: the dashboard, a process that lives for
    days, went on serving the tiers of the gate file it first read."""
    import os

    in_use = _models_on_file(tmp_path, monkeypatch)
    _write_gate({"ht_home": {"passed": False, "skill": 0.01}}, in_use)
    first = {r["key"]: r for r in gp.served_rows(1.3, 1.1, 0.5, n=500)}
    assert first["ht_home"]["tier"] == "B"

    gp.BACKTEST_PATH.write_text(json.dumps({"gate": {"ht_home": {"passed": True, "skill": 0.07}}, "inputs": in_use}))
    later = os.stat(gp.BACKTEST_PATH).st_mtime + 5
    os.utime(gp.BACKTEST_PATH, (later, later))          # no cache cleared: the file's own date says it moved
    second = {r["key"]: r for r in gp.served_rows(1.3, 1.1, 0.5, n=500)}
    assert second["ht_home"]["tier"] == "A" and second["ht_home"]["skill"] == 0.07
    assert second["ht_home"]["probability_pct"] == first["ht_home"]["probability_pct"]   # same simulation


def test_no_gate_file_and_an_unmeasured_one_give_no_tier(tmp_path, monkeypatch):
    in_use = _models_on_file(tmp_path, monkeypatch)
    assert gp.gate_state()["status"] == "no_file"
    _write_gate({"ht_home": {"passed": True, "skill": 0.07}}, in_use, unmeasured="the O/U 2.5 model has no out-of-fold file")
    state = gp.gate_state()
    assert state["status"] == "unmeasured" and state["gate"] == {} and "out-of-fold" in state["detail"]
    gp.BACKTEST_PATH.write_text("{not json")
    gp._GATE_CACHE.clear()
    assert gp.gate_state()["status"] == "unreadable"
    assert {r["tier"] for r in gp.served_rows(1.3, 1.1, 0.5, n=500)} == {"B"}


def test_the_health_check_says_when_the_gate_does_not_speak_for_the_served_rows(tmp_path, monkeypatch):
    """A gate that is missing, unmeasured or of other models leaves every
    simulator row without a tier. The page shows that as a B; the health
    report is where somebody is told why, with the command that takes it again."""
    from scripts.pipeline import health_check as hc

    in_use = _models_on_file(tmp_path, monkeypatch)
    verdict = hc.check_goal_timing_gate()
    assert verdict["status"] == "WARNING" and verdict["gate_status"] == "no_file"
    assert "goal_process --backtest" in verdict["detail"]

    _write_gate({"ht_home": {"passed": True, "skill": 0.07}, "draw": {"passed": False, "skill": 0.0}}, in_use,
                generated_at="2026-12-06T19:37:41+00:00")
    verdict = hc.check_goal_timing_gate()
    assert verdict["status"] == "OK" and "1 of 2 markets pass on 1520 matches, taken 2026-12-06" in verdict["detail"]

    (gp._ou_files(2.5)[1]).write_text(json.dumps({"line": 2.5, "trained_at": "ou25-2"}))     # released again
    gp._GATE_CACHE.clear()
    verdict = hc.check_goal_timing_gate()
    assert verdict["status"] == "WARNING" and verdict["gate_status"] == "other_models" and "ou25-2" in verdict["detail"]

    _write_gate({}, gp.models_in_use(), unmeasured="the O/U 2.5 model in use has no out-of-fold probabilities")
    verdict = hc.check_goal_timing_gate()
    assert verdict["status"] == "WARNING" and verdict["gate_status"] == "unmeasured"
    assert "no out-of-fold probabilities" in verdict["detail"]

    # a check that cannot run says so; it does not pass
    monkeypatch.setattr(gp, "gate_state", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    verdict = hc.check_goal_timing_gate()
    assert verdict["status"] == "WARNING" and "RuntimeError: boom" in verdict["detail"]


# ----------------------------------------------------------------- the gate --
def _season_world(tmp_path, monkeypatch, informative: bool, per_season: int = 40):
    """Three seasons of matches that end 2-0 or 0-2, half each. In the test
    season the regressors' out-of-fold numbers name the winner (informative) or
    say the same for every match. The O/U 2.5 model says 0.45 for all."""
    in_use = _models_on_file(tmp_path, monkeypatch)
    inc, mapping, xg_rows, ou_rows = [], [], [], []
    sid = 0
    for season in ("2021-2022", "2022-2023", "2023-2024"):
        for i in range(per_season):
            sid += 1
            mid = f"{season[:4]}-09-{i:02d}_H{i}_A{i}"
            home_wins = i % 2 == 0
            mapping.append({"match_id": mid, "sofascore_id": sid, "season": season, "league": "serie_a"})
            for minute in (20, 70):
                inc.append({"match_id": sid, "incident_type": "goal", "minute": minute, "added_time": 0,
                            "is_home": home_wins, "goal_type": "regular"})
            if season == "2023-2024":
                strong, weak = (2.4, 0.6) if informative else (1.4, 1.4)
                xg_rows.append({"match_id": mid, "pred_home": strong if home_wins else weak,
                                "pred_away": weak if home_wins else strong})
                ou_rows.append({"match_id": mid, "season": season, "p_over": 0.45, "over": 0})
    inc_p, map_p = tmp_path / "inc.parquet", tmp_path / "map.parquet"
    pd.DataFrame(inc).to_parquet(inc_p)
    pd.DataFrame(mapping).to_parquet(map_p)
    monkeypatch.setattr(gp, "INCIDENTS_PATH", inc_p)
    monkeypatch.setattr(gp, "MAPPING_PATH", map_p)
    monkeypatch.setattr(gp, "TIMELINE_PATH", tmp_path / "timeline.parquet")
    monkeypatch.setattr(gp, "FRAME_PATH", tmp_path / "no_frame.parquet")
    pd.DataFrame(xg_rows).assign(trained_at=in_use["xg"]).to_parquet(gp.XG_DIR / "xg_oof.parquet")
    pd.DataFrame(ou_rows).assign(trained_at=in_use["ou"]["2.5"]).to_parquet(gp.OU_DIR / "ou_2_5_oof.parquet")
    return in_use, xg_rows


def test_the_gate_scores_the_row_a_page_is_served(tmp_path, monkeypatch):
    """Every simulation of the backtest is run on the three numbers
    ``predict_goals`` builds from the models' out-of-fold output: the split of
    the regressors, the total and the P(over 2.5) of the O/U model. It used to
    simulate the feature frame's Poisson xG, which no page hands to the
    simulator, with no calibration."""
    from scripts.models.over_under_model import predict_goals

    in_use, xg_rows = _season_world(tmp_path, monkeypatch, informative=True)
    monkeypatch.setattr(gp, "N_GATE", 10)
    seen = []
    real_simulate = gp.simulate

    def spy(xg_h, xg_a, prof=None, n=20000, seed=0, p_over_2_5=None):
        seen.append((xg_h, xg_a, p_over_2_5))
        return real_simulate(xg_h, xg_a, prof, n=n, seed=seed, p_over_2_5=p_over_2_5)

    monkeypatch.setattr(gp, "simulate", spy)
    out = gp.backtest(n=300)

    served = []
    for r in xg_rows:
        goal = predict_goals("", "", "", home_xg=r["pred_home"], away_xg=r["pred_away"], ml_over={2.5: 0.45})
        served.append((goal.expected_home_goals, goal.expected_away_goals, goal.over_2_5))
    assert sorted(seen) == sorted(served) and len(seen) == 40
    assert all(over == 0.45 for _, _, over in seen)                 # calibrated on the O/U model's own number
    assert out["inputs"] == in_use and out["unmeasured"] is None
    assert out["test_seasons"] == ["2023-2024"] and out["n_matches"] == 40
    home = out["gate"]["home_win"]
    assert home["passed"] is True and home["skill"] > 0.3 and home["z"] >= gp.Z_GATE and home["n_events"] == 20
    assert gp.gate_state()["status"] == "ok" and gp.read_gate()["home_win"]["passed"] is True
    # one outcome nobody saw twenty times: no verdict to pass, whatever the skill
    assert out["gate"]["draw"]["n_events"] == 0 and out["gate"]["draw"]["passed"] is False


def test_regressors_that_say_the_same_for_every_match_pass_nothing(tmp_path, monkeypatch):
    _season_world(tmp_path, monkeypatch, informative=False)
    monkeypatch.setattr(gp, "N_GATE", 10)
    out = gp.backtest(n=300)
    assert out["n_matches"] == 40
    assert not any(g["passed"] for g in out["gate"].values())
    assert abs(out["gate"]["home_win"]["skill"]) < 0.05


def test_a_gate_taken_on_another_blend_share_gives_no_tier(tmp_path, monkeypatch):
    """The served P(over), the total and the number the simulation is
    calibrated on are ``share x classifier + (1 - share) x Poisson``. The
    component ledger may deploy a new share from a scheduled job: the gate
    measured the row of the old one. Read without clearing the cache: a
    long-lived process must see the weights file move."""
    from scripts.models import over_under_model
    from scripts.models.over_under_model import load_blend_weights

    in_use = _models_on_file(tmp_path, monkeypatch)
    assert in_use["ou_blend"] == {"2.5": 1.0} and gp.models_in_use() == in_use
    _write_gate({"vince_o_quasi_home_1": {"passed": True, "skill": 0.06}}, in_use)
    assert gp.gate_state()["status"] == "ok"

    over_under_model.OU_BLEND_WEIGHTS.write_text(json.dumps({"fitted_at": "2026-12-07", "weights": {"2.5": 0.9}}))
    assert load_blend_weights() == {"2.5": 0.9}   # the file is one the engine reads
    state = gp.gate_state()
    assert state["status"] == "other_models" and state["gate"] == {} and "0.9" in state["detail"]
    assert {r["tier"] for r in gp.served_rows(1.3, 1.1, 0.5, n=500)} == {"B"}

    # a share for a line with no model in use changes no served row
    over_under_model.OU_BLEND_WEIGHTS.write_text(json.dumps({"weights": {"1.5": 0.8}}))
    assert gp.gate_state()["status"] == "ok"


def test_the_gate_wants_enough_matches_of_each_outcome(tmp_path, monkeypatch):
    """Skill and z are there; forty matches are not two hundred of each outcome."""
    _season_world(tmp_path, monkeypatch, informative=True)
    out = gp.backtest(n=300)
    assert out["gate"]["home_win"]["skill"] > 0.3 and out["gate"]["home_win"]["z"] >= gp.Z_GATE
    assert out["gate"]["home_win"]["passed"] is False


def test_a_model_in_use_with_no_out_of_fold_file_leaves_the_gate_unmeasured(tmp_path, monkeypatch):
    """The served row has the O/U model's total in it. With no out-of-fold
    probabilities of THAT model nobody can rebuild the row for a played match:
    the file says so, and a gate taken earlier does not stand in."""
    in_use, _ = _season_world(tmp_path, monkeypatch, informative=True)
    monkeypatch.setattr(gp, "N_GATE", 10)
    assert gp.backtest(n=200)["gate"]["home_win"]["passed"] is True

    # the O/U model is released again; the out-of-fold file on disk is the old model's
    (gp._ou_files(2.5)[1]).write_text(json.dumps({"line": 2.5, "trained_at": "ou25-2"}))
    gp._GATE_CACHE.clear()
    out = gp.backtest(n=200)
    assert out["gate"] == {} and "O/U 2.5" in out["unmeasured"] and "out-of-fold" in out["unmeasured"]
    assert out["inputs"]["ou"] == {"2.5": "ou25-2"}
    assert json.loads(gp.BACKTEST_PATH.read_text())["unmeasured"] == out["unmeasured"]
    assert gp.gate_state()["status"] == "unmeasured"
    assert {r["tier"] for r in gp.served_rows(1.3, 1.1, 0.5, n=300)} == {"B"}

    # no regressors at all: no goal row is served, nothing to measure
    for name in gp.XG_MODELS:
        (gp.XG_DIR / name).unlink()
    gp._GATE_CACHE.clear()
    assert "no xG regressors" in gp.backtest(n=200)["unmeasured"]


def test_regressors_put_back_beside_another_trainings_out_of_fold_file_leave_the_gate_unmeasured(tmp_path, monkeypatch):
    """A rollback to a hand-named folder restores the regressors and their
    metadata and removes nothing: the out-of-fold file beside them is the
    newer regressors'. It carried no stamp and was believed: the gate
    simulated one set of regressors and signed with the other's stamp."""
    in_use, _ = _season_world(tmp_path, monkeypatch, informative=True)
    monkeypatch.setattr(gp, "N_GATE", 10)
    assert gp.backtest(n=200)["inputs"]["xg"] == "xg-1"

    gp.XG_METADATA.write_text(json.dumps({"trained_at": "xg-0"}))   # the older regressors, put back
    gp._GATE_CACHE.clear()
    out = gp.backtest(n=200)
    assert out["gate"] == {} and out["inputs"]["xg"] == "xg-0"
    assert "xG regressors" in out["unmeasured"] and "another training" in out["unmeasured"]
    assert gp.gate_state()["status"] == "unmeasured"

    # ... and a file with no stamp at all (written before 2026-12-06) is nobody's
    pd.read_parquet(gp.XG_DIR / "xg_oof.parquet").drop(columns="trained_at").to_parquet(gp.XG_DIR / "xg_oof.parquet")
    gp.XG_METADATA.write_text(json.dumps({"trained_at": "xg-1"}))
    assert "another training" in gp.backtest(n=200)["unmeasured"]


def test_with_no_ou_model_in_use_the_row_is_the_regressors_own_numbers(tmp_path, monkeypatch):
    """No promoted O/U model: the goal row carries the regressors' two numbers
    and no P(over 2.5), and the simulator is served (and scored) uncalibrated."""
    _season_world(tmp_path, monkeypatch, informative=True)
    for f in gp._ou_files(2.5):
        f.unlink()
    gp._GATE_CACHE.clear()
    seen = []
    real_simulate = gp.simulate
    monkeypatch.setattr(gp, "simulate", lambda xg_h, xg_a, prof=None, n=20000, seed=0, p_over_2_5=None: (
        seen.append((xg_h, xg_a, p_over_2_5)), real_simulate(xg_h, xg_a, prof, n=n, seed=seed, p_over_2_5=p_over_2_5))[1])
    out = gp.backtest(n=200)
    assert out["inputs"] == {"xg": "xg-1", "ou": {}, "ou_blend": {}} and out["n_matches"] == 40
    assert set(seen) == {(2.4, 0.6, None), (0.6, 2.4, None)}


def test_served_rows_refuse_a_league_the_gate_never_measured():
    gp._SERVED_CACHE.clear()
    assert gp.served_rows(1.3, 1.1, 0.5, n=500, league="premier_league") == []


def test_rare_event_rates_count_matches_not_events():
    """Two own goals in one match is ONE match with an own goal; a bench goal
    needs the scorer to have come on BEFORE the goal; shots decide box/halfway."""
    inc = pd.DataFrame({
        "match_id": [1, 1, 1, 1, 2, 2],
        "incident_type": ["goal", "goal", "substitution", "goal", "card", "goal"],
        "incident_class": ["ownGoal", "ownGoal", None, "regular", "red", "regular"],
        "minute": [10, 20, 60, 70, 30, 1], "added_time": [0] * 6,
        "player_id": ["9", "9", "", "77", "5", "8"], "player_in_id": ["", "", "77", "", "", ""],
        "is_home": [True] * 6, "card_type": [None, None, None, None, "red", None],
        "goal_type": ["ownGoal", "ownGoal", None, "regular", None, "regular"],
    })
    mp = pd.DataFrame({"match_id": ["2024-01-01_A_B", "2024-01-02_C_D"], "sofascore_id": [1, 2],
                       "season": ["2023-2024"] * 2, "league": ["serie_a"] * 2})
    shots = pd.DataFrame({"match_id": ["2024-01-01_A_B", "2024-01-01_A_B", "2024-01-02_C_D"],
                          "shot_x": [10.0, 30.0, 60.0], "shot_y": [50.0, 50.0, 50.0],
                          "is_goal": [True, True, True], "is_penalty": [True, False, False]})
    r = gp.rare_event_rates(inc, mp, shots, "serie_a")
    assert r["own_goal"] == {"rate": 0.5, "n_matches": 2, "n_events": 1}
    assert r["goal_from_bench"]["n_events"] == 1          # player 77 on at 60', scored at 70'
    assert r["goal_minute_1"]["n_events"] == 1 and r["red_card"]["n_events"] == 1
    assert r["goal_outside_box"]["n_events"] == 2         # x=30 (31.5 m) and x=60; x=10 (10.5 m) is inside
    assert r["goal_beyond_halfway"]["n_events"] == 1      # x=60 → 63 m
    assert r["penalty_awarded"]["n_events"] == 1
    assert gp.rare_event_rates(inc, mp, shots, "premier_league") == {}


def test_rare_event_rates_accept_shots_keyed_on_sofascore_id():
    """all_shots_with_xg.parquet keys on the Sofascore id as a string (measured
    2026-09-05: 0% canonical, 100% sofascore_id); the first live run returned
    0.0 for every shot-based rate because of it."""
    inc = pd.DataFrame({"match_id": [1], "incident_type": ["goal"], "incident_class": ["regular"], "minute": [5],
                        "added_time": [0], "player_id": ["1"], "player_in_id": [""], "is_home": [True],
                        "card_type": [None], "goal_type": ["regular"]})
    mp = pd.DataFrame({"match_id": ["2024-01-01_A_B"], "sofascore_id": [1], "season": ["2023-2024"], "league": ["serie_a"]})
    shots = pd.DataFrame({"match_id": ["1"], "shot_x": [30.0], "shot_y": [50.0], "is_goal": [True], "is_penalty": [False]})
    assert gp.rare_event_rates(inc, mp, shots, "serie_a")["goal_outside_box"]["n_events"] == 1


def test_calibration_outside_reachable_range_is_flagged_not_silent():
    prof = gp.default_profile()
    s = gp.simulate(1.2, 1.0, prof, n=4000, seed=1, p_over_2_5=0.001)
    assert s["calibration_saturated"] is True and s["calibration_k"] == gp.K_BOUNDS[0]
    assert s["calibration_achieved"] > 0.001            # what was actually served, on the record
    ok = gp.simulate(1.2, 1.0, prof, n=4000, seed=1, p_over_2_5=0.45)
    assert ok["calibration_saturated"] is False and abs(ok["calibration_achieved"] - 0.45) < 0.02
    gp._SERVED_CACHE.clear()
    gp._GATE_CACHE.clear()
    rows = gp.served_rows(1.2, 1.0, 0.001, n=2000)
    assert rows and all(r["calibration_saturated"] for r in rows) and all("key" in r for r in rows)


def test_var_rates_count_only_checked_matches_and_read_the_overturn_semantics():
    """incident_class = the on-field decision, confirmed=False = overturned by VAR
    (verified on disk 2026-09-05). Unchecked matches are not 'no VAR'."""
    inc = pd.DataFrame({
        "match_id": [1, 1, 2, 3, 4],
        "incident_type": ["varDecision", "goal", "var_checked", "goal", "inGamePenalty"],
        "incident_class": ["goalAwarded", "regular", "", "regular", "missed"],
        "minute": [23, 51, 0, 10, 70], "added_time": [0] * 5,
        "player_id": ["9", "8", "", "7", "6"], "player_in_id": [""] * 5, "is_home": [True] * 5,
        "card_type": [None] * 5, "goal_type": [None, "regular", None, "regular", None],
        "confirmed": [False, None, None, None, None],
    })
    mp = pd.DataFrame({"match_id": ["m1", "m2", "m3", "m4"], "sofascore_id": [1, 2, 3, 4],
                       "season": ["2025-2026"] * 4, "league": ["serie_a"] * 4})
    r = gp.rare_event_rates(inc, mp, None, "serie_a")
    # match 3 unchecked → excluded; match 4 fetched (missed penalty, no VAR) → counted as checked
    assert r["var_any"] == {"rate": round(1 / 3, 4), "n_matches": 3, "n_events": 1}
    assert r["var_goal_cancelled"]["n_events"] == 1 and r["var_penalty"]["n_events"] == 0
    assert r["own_goal"]["n_matches"] == 4                                    # non-VAR rates keep the full universe


def test_calibration_saturates_at_the_upper_bound_too_and_warns(caplog):
    import logging
    prof = gp.default_profile()
    with caplog.at_level(logging.WARNING, logger="scripts.models.goal_process"):
        s = gp.simulate(1.2, 1.0, prof, n=4000, seed=1, p_over_2_5=0.999)
    assert s["calibration_saturated"] is True and s["calibration_k"] == gp.K_BOUNDS[1]
    assert s["calibration_achieved"] < 0.999
    assert any("calibration saturated" in r.message for r in caplog.records)


def test_rare_event_conditioning_is_walk_forward_and_gated():
    """A referee who ALWAYS gives a red card in training must lift the test
    prediction above the base rate; the gate still refuses on n < 200."""
    rows, sids = [], []
    for season in ("2021-2022", "2022-2023", "2023-2024"):
        for i in range(60):
            sid = len(rows) + 1
            rows.append({"match_id": f"{season}_{i}", "sofascore_id": sid, "season": season, "league": "serie_a",
                         "home_team": f"H{i % 5}", "away_team": f"A{i % 7}", "referee": "Strict" if i % 3 == 0 else "Lenient"})
            sids.append((sid, i % 3 == 0))
    mp = pd.DataFrame(rows)
    matches = mp[["match_id", "referee"]]
    inc = pd.DataFrame([{"match_id": sid, "incident_type": "card", "incident_class": "red", "minute": 50, "added_time": 0,
                         "player_id": "1", "player_in_id": "", "is_home": True, "card_type": "red", "goal_type": None,
                         "confirmed": None} for sid, red in sids if red])
    out = gp.rare_event_conditioning(inc, mp, matches, None, "serie_a", min_train=100)
    assert out["red_card"]["ref"]["skill"] > 0.5 and out["red_card"]["ref"]["n"] == 60
    assert out["red_card"]["ref"]["passed"] is False                     # 60 rows < N_GATE
    assert out["red_card"]["teams"]["skill"] < out["red_card"]["ref"]["skill"]
