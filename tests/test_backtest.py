import numpy as np
import pandas as pd

from stockpred.backtest import long_short_weights, max_drawdown, run_backtest, sharpe


def _data(n_days=300, n_names=9, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2021-01-01", periods=n_days), [f"T{i}" for i in range(n_names)]],
                                     names=["date", "ticker"])
    y = pd.Series(rng.normal(0, 0.02, len(idx)), index=idx)
    return y


def test_weights_are_dollar_neutral():
    y = _data()
    w = long_short_weights(y)
    assert np.allclose(w.sum(axis=1), 0)
    assert np.allclose(w.abs().sum(axis=1), 1)


def test_perfect_foresight_makes_money_and_noise_does_not():
    y = _data()
    perfect = run_backtest(y, y, cost_bp=0)
    assert sharpe(perfect["net"]) > 5
    noise = pd.Series(np.random.default_rng(5).normal(size=len(y)), index=y.index)
    assert abs(sharpe(run_backtest(noise, y, cost_bp=0)["net"])) < 2.5


def test_costs_equal_turnover_times_rate():
    y = _data()
    pred = pd.Series(np.random.default_rng(2).normal(size=len(y)), index=y.index)
    a = run_backtest(pred, y, cost_bp=0)
    b = run_backtest(pred, y, cost_bp=10)
    assert np.allclose(a["net"] - b["net"], a["turnover"] * 10 / 1e4)


def test_max_drawdown():
    assert np.isclose(max_drawdown(pd.Series([0.1, -0.5, 0.2])), -0.5)
