"""The O/U trainer scores its out-of-fold probabilities against the price of the day.

"Beats the base rate" was the only bar until 2026-12-04, and a model can clear
it while being worse than the market it bets against, in which case every edge
it reports is its own error. These tests pin the benchmark's four verdicts on
synthetic seasons where the truth is known.
"""

import numpy as np
import pandas as pd

from scripts.models.train_over_under import (
    MARKET_MIN_ROWS,
    blend_with_market,
    fit_blend_weight,
    market_benchmark,
)

SEASONS = ["2021-2022", "2022-2023", "2023-2024", "2024-2025"]


def _world(n_per_season: int = 400, seed: int = 7):
    """True P(over) per match; a market that sees most of it; a 5% margin."""
    rng = np.random.default_rng(seed)
    n = n_per_season * len(SEASONS)
    true_logit = rng.normal(0.0, 0.5, n)
    hidden = rng.normal(0.0, 0.35, n)             # what the market does not know
    p_true = 1 / (1 + np.exp(-(true_logit + hidden)))
    p_market = 1 / (1 + np.exp(-true_logit))
    y = pd.Series((rng.random(n) < p_true).astype(int))
    over, under = 1 / (p_market * 1.05), 1 / ((1 - p_market) * 1.05)
    prices = pd.DataFrame({
        "odds_Avg_gt_2.5": over, "odds_Avg_lt_2.5": under,
        "odds_Max_gt_2.5": over * 1.03, "odds_Max_lt_2.5": under * 1.03,
        "odds_AvgC_gt_2.5": over, "odds_AvgC_lt_2.5": under,
    })
    seasons = pd.Series(np.repeat(SEASONS, n_per_season))
    return prices, y, seasons, p_true, p_market, hidden, rng


def test_a_model_that_knows_what_the_market_does_not_beats_it():
    prices, y, seasons, p_true, _, _, _ = _world()
    out = market_benchmark(prices, pd.Series(p_true), y, seasons, 2.5)
    assert out["verdict"] == "beats_market"
    assert out["model_vs_market"] > 0 and out["blend_vs_market"] > 0
    assert out["blend_vs_market_z"] >= 2.0
    assert out["blend_weight_latest"] > 0.5, "the blend leans on the model when the model is right"
    # the weight applied to a season is fitted on EARLIER seasons only: the first has none
    assert SEASONS[0] not in out["blend_weight_by_season"]
    assert out["blend_n"] == 400 * (len(SEASONS) - 1)


def test_a_noisy_model_is_no_edge_even_though_it_beats_the_base_rate():
    """The case the old gate promoted: informative against the base rate, worse than the price."""
    prices, y, seasons, _, p_market, _, rng = _world()
    noisy = 1 / (1 + np.exp(-(np.log(p_market / (1 - p_market)) * 0.8 + rng.normal(0, 0.25, len(y)))))
    base = float(y.mean())
    naive_ll = -(y * np.log(base) + (1 - y) * np.log(1 - base)).mean()
    model_ll = -(y * np.log(noisy) + (1 - y) * np.log(1 - noisy)).mean()
    assert model_ll < naive_ll, "precondition: this model does beat the base rate"

    out = market_benchmark(prices, pd.Series(noisy), y, seasons, 2.5)
    assert out["verdict"] == "no_edge"
    assert out["model_vs_market"] < 0
    assert out["blend_weight_latest"] < 0.5, "the fitted blend walks back toward the market"
    # its "edges" are its own noise: hundreds of bets, no significant profit at any threshold
    sweep = {row["edge_pp"]: row for row in out["stake_sweep"]}
    assert sweep[3.5]["bets"] > 100
    assert all(row["z"] < 2.0 for row in out["stake_sweep"] if row["bets"] >= 2)


def test_no_price_history_and_too_few_rows_are_said_not_scored():
    prices, y, seasons, p_true, _, _, _ = _world()
    assert market_benchmark(prices, pd.Series(p_true), y, seasons, 1.5)["verdict"] == "no_prices"
    assert market_benchmark(prices.drop(columns=["odds_Avg_gt_2.5"]), pd.Series(p_true), y, seasons, 2.5)[
        "verdict"] == "no_prices"

    few = pd.Series(p_true).copy()
    few.iloc[MARKET_MIN_ROWS - 1:] = np.nan       # one out-of-fold row short of the floor
    out = market_benchmark(prices, few, y, seasons, 2.5)
    assert out["verdict"] == "insufficient" and out["n"] == MARKET_MIN_ROWS - 1

    # an unusable price (<= 1.0, or missing) drops the row instead of pricing it
    broken = prices.copy()
    broken.loc[:9, "odds_Avg_gt_2.5"] = 1.0
    broken.loc[10:19, "odds_Avg_lt_2.5"] = np.nan
    assert market_benchmark(broken, pd.Series(p_true), y, seasons, 2.5)["n"] == len(y) - 20


def test_blend_weight_endpoints():
    p_model, p_market = np.array([0.7, 0.2, 0.55]), np.array([0.6, 0.4, 0.5])
    assert np.allclose(blend_with_market(p_model, p_market, 0.0), p_market)
    assert np.allclose(blend_with_market(p_model, p_market, 1.0), p_model)
    rng = np.random.default_rng(3)
    truth = rng.uniform(0.2, 0.8, 4000)
    y = (rng.random(4000) < truth).astype(float)
    coin = np.full(4000, 0.5)
    assert fit_blend_weight(truth, coin, y) == 1.0       # the model is the truth
    assert fit_blend_weight(coin, truth, y) == 0.0       # the market is
