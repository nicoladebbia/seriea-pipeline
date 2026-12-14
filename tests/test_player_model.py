"""Tests for the learned player model (scripts.betting.player_model).

Synthetic tables only. What the module is for:

* a row is trained on what the record held BEFORE its match, never on the match,
* a fixture is served the very inputs its row is trained on once played
  (a played matchday is cut out of the table, served as fixtures, compared),
* a blank is not a zero: a man the record never named, a count it left blank,
  a match the shot table does not cover,
* a fit lives in its own folder; the pointer names the one in use and the one
  before, and a played match is priced by a fit that ended before it.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.betting import player_model as pm

CLUBS = ("Inter", "Milan", "Roma", "Lazio")
LINE_OF = {
    0: "G",
    1: "D",
    2: "D",
    3: "D",
    4: "D",
    5: "M",
    6: "M",
    7: "M",
    8: "F",
    9: "F",
    10: "F",
    11: "D",
    12: "M",
    13: "F",
}


def league(rounds: int = 14, seasons=("2024-2025", "2025-2026"), seed: int = 5) -> pd.DataFrame:
    """Four clubs of fourteen men. Eleven start, the other three come on for
    twenty minutes two matches in three. Forwards shoot, defenders foul."""
    rng = np.random.default_rng(seed)
    rows, mid = [], 0
    pairs = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]
    for si, season in enumerate(seasons):
        for r in range(rounds):
            day = pd.Timestamp("2024-08-17") + pd.Timedelta(si * 364 + r * 7, "D")
            a, b, c, d = pairs[r % 3]
            for home, away in ((a, b), (c, d)) if r % 2 == 0 else ((b, a), (d, c)):
                mid += 1
                for club, opp, is_home in ((home, away, True), (away, home, False)):
                    for n in range(14):
                        starts = n < 11
                        if not starts and (r + n) % 3 == 0:
                            continue  # he stayed on the bench: the record has no row of him
                        minutes = 90.0 if starts else 20.0
                        line = LINE_OF[n]
                        shots = float(rng.poisson({"F": 2.4, "M": 1.0, "D": 0.4, "G": 0.0}[line] * minutes / 90))
                        rows.append(
                            {
                                "player_id": club * 100 + n,
                                "player_name": f"{CLUBS[club]} {n}",
                                "team": CLUBS[club],
                                "opponent": CLUBS[opp],
                                "position": line,
                                "date": day,
                                "minutes": minutes,
                                "is_starter": starts,
                                "is_home": is_home,
                                "match_id": mid,
                                "season": season,
                                "total_shots": shots,
                                "shots_on_target": float(rng.binomial(int(shots), 0.4)),
                                "goals": float(rng.binomial(int(shots), 0.12)),
                                "assists": float(rng.random() < 0.05),
                                "xg": round(shots * 0.11, 3),
                                "xa": 0.05,
                                "fouls": float(
                                    rng.poisson({"F": 0.8, "M": 1.3, "D": 1.5, "G": 0.05}[line] * minutes / 90)
                                ),
                                "was_fouled": float(rng.poisson(1.0 * minutes / 90)),
                                "yellow_cards": float(rng.random() < 0.15),
                                "offsides": float(rng.random() < 0.1),
                            }
                        )
    return pd.DataFrame(rows)


def entries(side: pd.DataFrame) -> list[dict]:
    return [
        {"player_id": int(pid), "position": pos, "is_starter": bool(st)}
        for pid, pos, st in zip(side["player_id"], side["position"], side["is_starter"], strict=True)
    ]


def same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.isclose(a, b, rtol=1e-4, atol=1e-5) | (np.isnan(a) & np.isnan(b))


# ── the inputs ───────────────────────────────────────────────────────────────


def test_a_row_is_trained_on_what_the_record_held_before_its_match():
    """Rewrite everything a man did in his LAST match: no input of that row
    moves, and every rate of the row after it would."""
    table = league()
    frame = pm.training_frame(pm.build_state(table, shots=None))
    last = table[table["date"] == table["date"].max()].index
    changed = table.copy()
    for c in pm.HISTORY_STATS:
        changed.loc[last, c] = changed.loc[last, c] + 7.0
    changed.loc[last, "minutes"] = 55.0
    again = pm.training_frame(pm.build_state(changed, shots=None))
    feats = pm.usable_features(frame)
    on_the_day = (frame["date"] == table["date"].max()).to_numpy()
    assert same(
        frame.loc[on_the_day, feats].to_numpy(dtype=float), again.loc[on_the_day, feats].to_numpy(dtype=float)
    ).all()


def test_the_first_row_of_a_man_has_no_rate_and_no_appearances():
    frame = pm.training_frame(pm.build_state(league(), shots=None))
    first = frame.sort_values("date").groupby("player_id").head(1)
    assert (first["apps_prior"] == 0).all() and (first["cum_min"] == 0).all() and (first["prior_n"] == 0).all()
    assert first["car_total_shots"].isna().all() and first["ew_fouls"].isna().all()
    assert first["days_rest"].isna().all() and first["min_last"].isna().all()


def test_a_fixture_is_served_the_row_it_is_trained_on_once_played():
    """Cut a played matchday out of the table, serve it as fixtures from what is
    left, and put every input next to the row the trainer builds for it."""
    table = league()
    frame = pm.training_frame(pm.build_state(table, shots=None))
    days = sorted(table["date"].unique())
    compared = 0
    for day in (days[5], days[-1]):
        before = pm.build_state(table[table["date"] < day].reset_index(drop=True), shots=None)
        played = frame[frame["date"] == day]
        for _, rows in played.groupby("match_id"):
            home, away = rows[rows["is_home"]], rows[~rows["is_home"].astype(bool)]
            served = pm.match_frame(
                before, home["team"].iloc[0], away["team"].iloc[0], entries(home), entries(away), date=day
            )
            trained = pd.concat([home, away])
            a = served[list(pm.FEATURES)].to_numpy(dtype=float)
            b = trained[list(pm.FEATURES)].to_numpy(dtype=float)
            differ = [pm.FEATURES[j] for j in np.where(~same(a, b).all(axis=0))[0]]
            assert not differ, f"served and trained differ on {differ}"
            compared += len(trained)
    assert compared > 80


def test_as_of_serves_the_record_as_it_stood_before_the_day():
    """A match already in the table, asked for as before it: the same inputs as
    a table that ends the day before."""
    table = league()
    day = sorted(table["date"].unique())[-1]
    rows = table[table["date"] == day]
    one = rows[rows["match_id"] == rows["match_id"].iloc[0]]
    home, away = one[one["is_home"]], one[~one["is_home"].astype(bool)]
    args = (home["team"].iloc[0], away["team"].iloc[0], entries(home), entries(away))
    whole = pm.build_state(table, shots=None)
    cut = pm.build_state(table[table["date"] < day].reset_index(drop=True), shots=None)
    as_before = pm.match_frame(whole, *args, date=day, as_of=day)[list(pm.FEATURES)].to_numpy(dtype=float)
    truth = pm.match_frame(cut, *args, date=day)[list(pm.FEATURES)].to_numpy(dtype=float)
    with_the_match = pm.match_frame(whole, *args, date=day)[list(pm.FEATURES)].to_numpy(dtype=float)
    assert same(as_before, truth).all()
    assert not same(with_the_match, truth).all()


def test_a_man_the_record_never_named_is_a_debutant_and_one_with_no_line_is_not_priced():
    state = pm.build_state(league(), shots=None)
    sheet = [
        {"player_id": 1, "position": "F", "is_starter": True},  # in the record
        {"player_id": 99999, "position": "M", "is_starter": True},  # new signing, line on the sheet
        {"player_name": "Nobody", "player_id": None, "position": None, "is_starter": False},
        {"player_name": "Inter 9", "player_id": None, "position": None, "is_starter": True},
    ]
    x = pm.match_frame(state, "Inter", "Milan", sheet, [], date="2026-06-01")
    assert x["_known"].tolist() == [True, False, False, True]
    assert x["_priced"].tolist() == [True, True, False, True]
    new = x.iloc[1]
    assert new["apps_prior"] == 0 and new["cum_min"] == 0 and np.isnan(new["car_total_shots"])
    assert new["pos_code"] == pm.POSITION_CODE["M"]
    # a name the record writes is the man, and the line is the record's for him
    assert x.iloc[3]["_player_id"] == 9 and x.iloc[3]["pos_code"] == pm.POSITION_CODE["F"]
    # the debutant's row is what the trainer holds for a first appearance
    frame = pm.training_frame(state)
    first = frame.sort_values("date").groupby("player_id").head(1).iloc[0]
    for c in pm.COUNT_INPUTS:
        assert new[c] == first[c] == 0


def test_a_count_the_record_holds_blank_is_in_no_rate():
    table = league(rounds=6, seasons=("2025-2026",))
    man = table[table["player_id"] == 8].sort_values("date").index
    table.loc[man[1], "total_shots"] = np.nan
    frame = pm.training_frame(pm.build_state(table, shots=None)).set_index(["player_id", "match_id"])
    his = table.loc[man]
    third = frame.loc[(8, his["match_id"].iloc[3])]
    counted = his.iloc[[0, 2]]
    assert third["car_total_shots"] == pytest.approx(
        counted["total_shots"].sum() / counted["minutes"].sum() * 90, rel=1e-4
    )
    # his fouls of that match still count
    assert third["car_fouls"] == pytest.approx(
        his.iloc[:3]["fouls"].sum() / his.iloc[:3]["minutes"].sum() * 90, rel=1e-4
    )


def test_a_match_the_shot_table_does_not_cover_is_not_a_match_with_no_shots():
    table = league(rounds=6, seasons=("2025-2026",))
    his = table[table["player_id"] == 8].sort_values("date")
    covered = his["match_id"].iloc[[1, 2]].tolist()
    shots = pd.DataFrame({"match_id": covered, "player_id": [8, 8], **{k: [0.0, 0.0] for k in pm.SHOT_KINDS}})
    shots.loc[:, "sh_n"] = [3.0, 1.0]
    shots.loc[:, "sh_head"] = [1.0, 0.0]
    frame = pm.training_frame(pm.build_state(table, shots=shots)).set_index(["player_id", "match_id"])
    fourth = frame.loc[(8, his["match_id"].iloc[3])]
    minutes = his["minutes"].iloc[[1, 2]].sum()  # the first match is not in the shot table
    assert fourth["car_sh_n"] == pytest.approx(4.0 / minutes * 90, rel=1e-4)
    assert fourth["car_sh_head"] == pytest.approx(1.0 / minutes * 90, rel=1e-4)
    assert np.isnan(frame.loc[(8, his["match_id"].iloc[1])]["car_sh_n"])  # nothing covered before it
    # no shot table at all: the shot inputs are blank, and left out of a fit
    bare = pm.training_frame(pm.build_state(table, shots=None))
    assert "car_sh_n" not in pm.usable_features(bare) and "car_total_shots" in pm.usable_features(bare)


def test_a_sheet_of_ten_names_does_not_read_as_an_eleven_that_shoots_less():
    state = pm.build_state(league(), shots=None)
    men, _, _ = pm.snapshot(state)
    eleven = [{"player_id": n, "position": LINE_OF[n], "is_starter": True} for n in range(11)]
    full = pm.match_frame(state, "Inter", "Milan", eleven, [], date="2026-06-01")
    ten = pm.match_frame(state, "Inter", "Milan", eleven[:10], [], date="2026-06-01")
    mean = float(men.loc[list(range(11)), "ew_total_shots"].mean())
    assert full["xi_total_shots"].iloc[0] == pytest.approx(mean * 11, rel=1e-4)
    assert ten["xi_total_shots"].iloc[0] == pytest.approx(
        float(men.loc[list(range(10)), "ew_total_shots"].mean()) * 11, rel=1e-4
    )
    assert full["share_total_shots"].iloc[8] == pytest.approx(men.loc[8, "ew_total_shots"] / (mean * 11), rel=1e-4)


def test_a_table_without_an_input_column_says_which():
    with pytest.raises(pm.ModelInputsMissing) as err:
        pm.build_state(league(rounds=2).drop(columns=["xa"]), shots=None)
    assert "xa" in str(err.value)


# ── the fit ──────────────────────────────────────────────────────────────────


def test_a_season_is_predicted_by_models_fitted_on_the_seasons_before_it(monkeypatch):
    monkeypatch.setattr(pm, "MIN_FIT_ROWS", 50)
    frame = pm.training_frame(pm.build_state(league(seasons=("2023-2024", "2024-2025", "2025-2026")), shots=None))
    fitted_on: list[list[str]] = []
    real = pm.fit_models

    def spy(train, *a, **k):
        fitted_on.append(sorted(train["season"].unique()))
        return real(train, *a, **k)

    monkeypatch.setattr(pm, "fit_models", spy)
    oof = pm.walk_forward(frame, ("2024-2025", "2025-2026"), ("total_shots",), pm.usable_features(frame), rounds=20)
    assert fitted_on == [["2023-2024"], ["2023-2024", "2024-2025"]]
    scored = oof["lam_total_shots"].notna()
    assert set(frame.loc[scored, "season"]) == {"2024-2025", "2025-2026"}
    assert (oof.loc[scored, "fold"] == frame.loc[scored, "season"]).all()
    # a forward is expected to shoot more than a defender, in the eleven more than off the bench
    said = frame.assign(lam=oof["lam_total_shots"])[scored]
    by = said.groupby(["role", "position"])["lam"].mean()
    assert by[(pm.STARTER, "F")] > by[(pm.STARTER, "D")] and by[(pm.STARTER, "F")] > by[(pm.SUB, "F")]


def _fit(tmp_path, monkeypatch, through: str, table: pd.DataFrame | None = None) -> dict:
    monkeypatch.setattr(pm, "MIN_FIT_ROWS", 50)
    frame = pm.training_frame(pm.build_state(table if table is not None else league(), shots=None))
    frame = frame[frame["date"] <= pd.Timestamp(through)]
    feats = pm.usable_features(frame)
    models = pm.fit_models(frame, ("total_shots", "fouls"), feats, rounds=10)
    return pm.save_models(
        models,
        {
            "trained_at": f"{through}T06:00:00+00:00",
            "trained_through": through,
            "feature_version": pm.FEATURE_VERSION,
            "features": feats,
        },
        tmp_path,
    )


def test_a_fit_is_a_folder_and_the_pointer_names_the_one_in_use_and_the_one_before(tmp_path, monkeypatch):
    first = _fit(tmp_path, monkeypatch, "2025-10-01")
    current, previous = pm.load_models(tmp_path)
    assert current is not None and previous is None
    assert current.stats(pm.STARTER) == ["fouls", "total_shots"]
    second = _fit(tmp_path, monkeypatch, "2025-11-01")
    third = _fit(tmp_path, monkeypatch, "2025-11-20")
    current, previous = pm.load_models(tmp_path)
    assert current.trained_at == third["trained_at"] and previous.trained_at == second["trained_at"]
    folders = sorted(f"{pm.FITS}/{p.name}" for p in (tmp_path / pm.FITS).iterdir())
    assert folders == sorted([second["folder"], third["folder"]]) and first["folder"] not in folders
    # the served number is the saved model's
    state = pm.build_state(league(), shots=None)
    x = pm.match_frame(
        state,
        "Inter",
        "Milan",
        [{"player_id": 9, "position": "F", "is_starter": True}],
        [{"player_id": 101, "position": "D", "is_starter": True}],
        date="2026-06-01",
    )
    said = current.expected(x, pm.STARTER)
    assert set(said) == {"total_shots", "fouls"} and said["total_shots"][0] > said["total_shots"][1] > 0


def test_what_a_dead_run_left_half_written_is_removed_and_a_run_still_writing_is_not(tmp_path, monkeypatch):
    import os
    import time

    _fit(tmp_path, monkeypatch, "2025-10-01")
    dead, live = tmp_path / pm.FITS / ".model_dead.1.tmp", tmp_path / pm.FITS / ".model_live.2.tmp"
    dead.mkdir()
    live.mkdir()
    long_ago = time.time() - pm.STALE_FIT_S - 60
    os.utime(dead, (long_ago, long_ago))
    _fit(tmp_path, monkeypatch, "2025-11-01")
    assert not dead.exists() and live.exists()
    assert pm.load_models(tmp_path)[0] is not None


def test_a_played_match_is_priced_by_a_fit_that_ended_before_it(tmp_path, monkeypatch):
    _fit(tmp_path, monkeypatch, "2025-11-01")
    _fit(tmp_path, monkeypatch, "2025-11-20")
    current, previous = pm.load_models(tmp_path)
    assert pm.model_for(None, tmp_path) == (current, False)  # a fixture: the fit in use
    assert pm.model_for("2025-11-25", tmp_path) == (current, False)  # played after both
    assert pm.model_for("2025-11-10", tmp_path) == (previous, False)  # the fit in use has seen it
    assert pm.model_for("2025-10-20", tmp_path) == (previous, True)  # both have: said so
    assert pm.model_for(None, tmp_path / "nothing") == (None, False)


def test_a_fit_of_other_inputs_is_not_loaded(tmp_path, monkeypatch):
    _fit(tmp_path, monkeypatch, "2025-11-01")
    pointer = json.loads((tmp_path / pm.POINTER).read_text())
    pointer["current"]["feature_version"] = pm.FEATURE_VERSION + 1
    (tmp_path / pm.POINTER).write_text(json.dumps(pointer))
    pm._LOADED.clear()
    assert pm.load_models(tmp_path) == (None, None)
