"""The release gate compares the candidate with something MEASURED ON THE SAME
ROWS: the incumbent when one can be scored out of sample, the base rate when
none can. It never compares with a fixed number.

The absolute thresholds (acc>=0.50, ll<=1.00) froze production for 130 days:
every candidate was rejected on numbers measured on TODAY's folds while the
incumbent's 1.004 was measured on its own older, easier folds. They survived
as the fallback for "no incumbent", and on 2026-12-04 that fallback rejected
the first model trained without the end-of-season squad values at 1.0001
against 1.0000: three seeds scored 0.9991 / 1.0001 / 1.0009 and the mean's
standard error on 1,140 matches is 0.012, so the bar sat inside the noise of
what it measured. On the same matches the training prior scored 1.089.
"""

import numpy as np
import pandas as pd

from scripts.models.retrain_no_odds_catboost import (
    BASELINE_MIN_SKILL,
    BASELINE_MIN_Z,
    CATASTROPHIC_ACC,
    CATASTROPHIC_LL,
    MARKET_MIN_ROWS,
    REL_GATE_TOLERANCE,
    _row_losses,
    evaluate_gate,
    fold_benchmarks,
    market_1x2_proba,
    market_benchmark,
    walk_forward_validate,
)


def _last3(*folds):
    return pd.DataFrame(
        [
            {
                "accuracy": acc,
                "log_loss": ll,
                "brier_score": brier,
                "n_test": n,
                "inc_log_loss": inc_ll,
                "inc_accuracy": inc_acc,
            }
            for (ll, acc, brier, n, inc_ll, inc_acc) in folds
        ]
    )


def _measured(*folds):
    """Gate folds with a base rate on them: (log_loss, naive, n, sd of the per-match difference)."""
    rows = []
    for ll, naive, n, sd in folds:
        mean = naive - ll
        rows.append(
            {
                "accuracy": 0.51,
                "log_loss": ll,
                "brier_score": 0.20,
                "n_test": n,
                "inc_log_loss": None,
                "inc_accuracy": None,
                "naive_log_loss": naive,
                "vs_naive_sum": n * mean,
                "vs_naive_sumsq": (n - 1) * sd**2 + n * mean**2,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# relative mode
# ---------------------------------------------------------------------------


def test_candidate_better_than_incumbent_promotes_past_absolute_bar():
    """The freeze scenario: candidate fails the old absolute bar (ll>1.00,
    acc<0.50) but beats the incumbent on the same rows — it must ship."""
    last3 = _last3((1.005, 0.49, 0.201, 400, 1.020, 0.48))
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "relative"
    assert rejections == [], rejections


def test_candidate_worse_than_incumbent_rejected():
    last3 = _last3((1.020, 0.51, 0.201, 400, 1.005, 0.51))
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "relative"
    assert any("worse than incumbent" in r for r in rejections)


def test_candidate_within_tolerance_promotes():
    inc = 1.010
    cand = inc + REL_GATE_TOLERANCE - 0.001
    last3 = _last3((cand, 0.50, 0.201, 400, inc, 0.50))
    rejections, info = evaluate_gate(last3)
    assert rejections == [], rejections


def test_catastrophic_floor_beats_a_broken_incumbent():
    """Candidate better than a broken incumbent but near-random on its own:
    the floors must still reject (never promote noise 'because the incumbent
    is worse')."""
    last3 = _last3((CATASTROPHIC_LL + 0.03, 0.45, 0.24, 400, CATASTROPHIC_LL + 0.20, 0.40))
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "relative"
    assert any("catastrophic floor" in r for r in rejections)
    # accuracy floor too
    last3 = _last3((1.00, CATASTROPHIC_ACC - 0.02, 0.20, 400, 1.05, 0.40))
    rejections, _ = evaluate_gate(last3)
    assert any("catastrophic floor" in r for r in rejections)


def test_weighting_is_by_n_test():
    """A big fold where the candidate wins must outvote a small (but still
    gate-eligible) fold where it loses — the tiny-fold lesson, applied to the
    relative comparison."""
    last3 = _last3(
        (1.000, 0.52, 0.200, 760, 1.030, 0.50),  # candidate much better, big n
        (1.020, 0.50, 0.202, 210, 1.010, 0.51),  # candidate worse, small n
    )
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "relative"
    assert rejections == [], rejections
    # flipped weights: the loss now dominates
    last3 = _last3(
        (1.000, 0.52, 0.200, 210, 1.030, 0.50),
        (1.020, 0.50, 0.202, 760, 1.001, 0.51),
    )
    rejections, _ = evaluate_gate(last3)
    assert any("worse than incumbent" in r for r in rejections)


def test_an_incumbent_on_the_rows_outranks_the_base_rate():
    """Beating the base rate is the weaker claim: when the incumbent can be
    scored on a gate fold, it decides, however far the prior is behind."""
    last3 = _measured((1.020, 1.090, 400, 0.45))
    last3["inc_log_loss"], last3["inc_accuracy"] = 1.005, 0.51
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "relative"
    assert any("worse than incumbent" in r for r in rejections)


def test_the_record_says_where_the_model_stands_against_the_base_rate_in_every_mode():
    """A model released on "not worse than the one on file" carried no number
    against the base rate at all, and the pages called every 1X2 row tier A
    ("skill above base rate on held-out data") by a constant. The record holds
    the comparison whenever the gate folds carry a prior, whoever decided."""
    relative = _measured((1.000, 1.090, 400, 0.45), (0.990, 1.088, 380, 0.45))
    relative["inc_log_loss"], relative["inc_accuracy"] = 1.001, 0.51
    rejections, info = evaluate_gate(relative)
    assert info["mode"] == "relative" and rejections == []
    base = info["vs_base_rate"]
    assert base["n_matches"] == 780 and base["naive_log_loss"] > base["log_loss"]
    assert base["skill"] > BASELINE_MIN_SKILL and base["z"] > BASELINE_MIN_Z
    assert (base["min_skill"], base["min_z"]) == (BASELINE_MIN_SKILL, BASELINE_MIN_Z)

    _, info = evaluate_gate(_measured((1.0086, 1.0898, 380, 0.459), (0.9821, 1.0907, 380, 0.459)))
    assert info["mode"] == "baseline"
    assert (info["vs_base_rate"]["skill"], info["vs_base_rate"]["z"]) == (info["skill_vs_naive"], info["vs_naive_z"])

    # folds with no prior on them: nothing is claimed
    _, info = evaluate_gate(_last3((1.00, 0.52, 0.20, 380, 1.01, 0.51)))
    assert info["mode"] == "relative" and info["vs_base_rate"] is None


# ---------------------------------------------------------------------------
# baseline mode: nothing to compare with but the prior
# ---------------------------------------------------------------------------


def test_the_december_candidate_ships_on_what_it_measurably_is():
    """The three real gate folds of 2026-12-04 (median seed): 1.0001 on
    average, a miss of the old 1.00 bar by a 120th of its standard error, and
    0.089 nats better than the prior on the same 1,140 matches."""
    last3 = _measured(
        (1.0086, 1.0898, 380, 0.459),
        (0.9821, 1.0907, 380, 0.459),
        (1.0095, 1.0869, 380, 0.459),
    )
    assert last3["log_loss"].mean() > 1.00  # what the frozen bar rejected

    rejections, info = evaluate_gate(last3)

    assert info["mode"] == "baseline"
    assert rejections == [], rejections
    assert info["n_matches"] == 1140
    assert info["skill_vs_naive"] > 0.07
    assert info["vs_naive_z"] > 6


def test_a_candidate_level_with_the_base_rate_is_rejected():
    last3 = _measured((1.085, 1.089, 380, 0.30), (1.086, 1.090, 380, 0.30))
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "baseline"
    assert info["skill_vs_naive"] < BASELINE_MIN_SKILL
    assert any("Skill over the base rate" in r for r in rejections)


def test_a_margin_the_sample_cannot_tell_from_luck_is_rejected():
    """Skill above the floor on 210 noisy matches: the size is there, the
    evidence is not."""
    last3 = _measured((1.060, 1.090, 210, 0.50))
    rejections, info = evaluate_gate(last3)
    assert info["skill_vs_naive"] >= BASELINE_MIN_SKILL
    assert info["vs_naive_z"] < BASELINE_MIN_Z
    assert [r for r in rejections if "Skill" in r] == []
    assert any("paired z" in r for r in rejections)


def test_folds_with_nothing_measured_on_them_fail_closed():
    """No incumbent and no base rate: there is no claim to check, so no release."""
    bare = pd.DataFrame([{"accuracy": 0.52, "log_loss": 0.99, "brier_score": 0.20, "n_test": 400}])
    rejections, info = evaluate_gate(bare)
    assert info["mode"] == "unmeasured"
    assert rejections

    empty_cols = _last3((0.99, 0.52, 0.20, 400, None, None))
    rejections, info = evaluate_gate(empty_cols)
    assert info["mode"] == "unmeasured"
    assert rejections


def test_catastrophic_floor_applies_against_a_bad_base_rate_too():
    """A prior that misses the test seasons badly makes anything look skilful;
    near-random output still does not ship."""
    last3 = _measured((CATASTROPHIC_LL + 0.01, 1.25, 400, 0.30))
    rejections, info = evaluate_gate(last3)
    assert info["mode"] == "baseline"
    assert info["skill_vs_naive"] > BASELINE_MIN_SKILL
    assert any("catastrophic floor" in r for r in rejections), rejections


# ---------------------------------------------------------------------------
# what a fold measures: the prior and the price, on its own rows
# ---------------------------------------------------------------------------


def test_the_base_rate_is_the_training_share_scored_on_the_test_rows():
    y_train = np.array([0, 0, 1, 2])  # H 50%, D 25%, A 25%
    y_test = np.array([0, 1, 2, 0])
    proba = np.array([[0.6, 0.2, 0.2], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5], [0.5, 0.3, 0.2]])

    out = fold_benchmarks(y_train, y_test, proba, None)

    naive = -np.log([0.5, 0.25, 0.25, 0.5])
    model = -np.log([0.6, 0.4, 0.5, 0.5])
    assert out["naive_log_loss"] == naive.mean()
    assert np.isclose(out["vs_naive_sum"], (naive - model).sum())
    assert np.isclose(out["vs_naive_sumsq"], ((naive - model) ** 2).sum())
    assert out["market_n"] == 0 and out["market_log_loss"] is None


def test_the_price_is_scored_only_on_the_rows_that_have_one():
    y_train = np.array([0, 1, 2])
    y_test = np.array([0, 1, 2])
    proba = np.array([[0.5, 0.3, 0.2], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]])
    market = np.array([[0.7, 0.2, 0.1], [np.nan, np.nan, np.nan], [0.1, 0.2, 0.7]])

    out = fold_benchmarks(y_train, y_test, proba, market)

    assert out["market_n"] == 2
    assert np.isclose(out["market_log_loss"], -np.log([0.7, 0.7]).mean())
    assert np.isclose(out["model_log_loss_priced"], -np.log([0.5, 0.6]).mean())
    # yardstick minus model: negative, the price is better on both rows
    assert out["vs_market_sum"] < 0


def test_the_price_is_the_sharpest_one_the_row_has():
    df = pd.DataFrame(
        {
            "odds_PSH": [2.0, np.nan, np.nan, 1.0],
            "odds_PSD": [4.0, np.nan, np.nan, 3.0],
            "odds_PSA": [4.0, np.nan, np.nan, 3.0],
            "odds_AvgH": [3.0, 2.5, np.nan, np.nan],
            "odds_AvgD": [3.0, 2.5, np.nan, np.nan],
            "odds_AvgA": [3.0, 5.0, np.nan, np.nan],
        }
    )

    p = market_1x2_proba(df)

    assert np.allclose(p[0], [0.5, 0.25, 0.25])  # Pinnacle, not the 1/3 the average says
    assert np.allclose(p[1], [0.4, 0.4, 0.2])  # no Pinnacle: the average
    assert np.isnan(p[2]).all()  # nothing priced
    assert np.isnan(p[3]).all()  # a price of 1.0 is not a price
    assert np.allclose(p[:2].sum(axis=1), 1.0)


def _priced_folds(model_ll, market_ll, n, sd):
    mean = market_ll - model_ll
    return pd.DataFrame(
        [
            {
                "market_n": n,
                "market_log_loss": market_ll,
                "model_log_loss_priced": model_ll,
                "vs_market_sum": n * mean,
                "vs_market_sumsq": (n - 1) * sd**2 + n * mean**2,
            }
        ]
    )


def test_beating_the_base_rate_is_not_beating_the_price():
    """The December numbers again: 0.033 nats behind Pinnacle, z -3.8."""
    out = market_benchmark(_priced_folds(1.0000, 0.9667, 1140, 0.30))
    assert out["verdict"] == "no_edge"
    assert out["model_vs_market"] < 0 and out["model_vs_market_z"] < -3
    assert out["n"] == 1140


def test_the_market_verdict_needs_rows_and_a_margin():
    assert market_benchmark(pd.DataFrame([{"log_loss": 1.0}]))["verdict"] == "no_prices"
    assert market_benchmark(_priced_folds(0.95, 0.97, 0, 0.3))["verdict"] == "no_prices"
    assert market_benchmark(_priced_folds(0.95, 0.97, MARKET_MIN_ROWS - 1, 0.3))["verdict"] == "insufficient"
    # ahead, inside the noise
    assert market_benchmark(_priced_folds(0.965, 0.967, 1200, 0.30))["verdict"] == "no_edge"
    # ahead by more than the sample can put down to luck
    assert market_benchmark(_priced_folds(0.930, 0.967, 1200, 0.30))["verdict"] == "beats_market"


def test_row_losses_read_the_class_the_match_ended_in():
    proba = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    assert np.allclose(_row_losses(np.array([1, 2]), proba), -np.log([0.3, 0.8]))


def test_the_walk_forward_writes_both_yardsticks_on_every_fold():
    """End to end on a frame with real signal: each fold row carries the
    numbers the gate and the market line are computed from, and the gate
    passes on them without an incumbent anywhere."""
    rng = np.random.default_rng(3)
    rows, labels = [], []
    for i in range(8):                                   # five seasons train the first fold
        for _ in range(260):
            a, b = rng.normal(size=2)
            rows.append({"_season": f"20{17 + i}-20{18 + i}", "f_a": a, "f_b": b})
            labels.append("H" if a - b > 0.35 else ("A" if a - b < -0.35 else "D"))
    X = pd.DataFrame(rows)
    y_str = pd.Series(labels)
    y = y_str.map({"H": 0, "D": 1, "A": 2})
    market = np.tile([0.4, 0.3, 0.3], (len(X), 1))
    market[::7] = np.nan  # one row in seven has no price

    cv = walk_forward_validate(
        X,
        y,
        y_str,
        params={
            "iterations": 60,
            "depth": 3,
            "verbose": False,
            "allow_writing_files": False,
            "loss_function": "MultiClass",
            "random_seed": 1,
        },
        market_proba=market,
    )

    assert len(cv) == 3
    assert cv["naive_log_loss"].notna().all()
    assert (cv["market_n"] > 0).all() and (cv["market_n"] < cv["n_test"]).all()
    assert (cv["log_loss"] < cv["naive_log_loss"]).all()

    rejections, info = evaluate_gate(cv[cv["n_test"] >= 200].tail(3))
    assert info["mode"] == "baseline"
    assert rejections == [], rejections
    # the flat stand-in price knows nothing: the model is far ahead of it
    assert market_benchmark(cv)["verdict"] == "beats_market"
