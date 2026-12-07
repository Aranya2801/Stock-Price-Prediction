"""Turning forecasts into a portfolio.

The test is a daily long-short portfolio: buy the top third of stocks by
forecast, short the bottom third, equal weights, 50% gross on each side. It
is market neutral, so a model doesn't get credit for the fact that these
particular stocks went up a lot (they are in the universe because they
survived and grew, see the README).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def long_short_weights(pred: pd.Series, frac: float = 1 / 3, min_names: int = 6) -> pd.DataFrame:
    def one(s):
        s = s.droplevel("date")
        w = pd.Series(0.0, index=s.index)
        if len(s) < min_names:
            return w
        k = max(int(np.floor(len(s) * frac)), 1)
        ranked = s.sort_values(kind="mergesort")
        w[ranked.index[-k:]] = 0.5 / k
        w[ranked.index[:k]] = -0.5 / k
        return w

    return pred.groupby(level="date").apply(one).unstack("ticker").fillna(0.0)


def smooth_forecast(pred: pd.Series, halflife: float) -> pd.Series:
    """Exponentially weighted average of each stock's past forecasts.

    Daily forecasts flip a lot from one day to the next, and most of the gross
    edge goes to the broker. Smoothing trades a little signal for much less
    turnover. Only past forecasts are used, so it is still causal.
    """
    if not halflife:
        return pred
    return pred.groupby(level="ticker", group_keys=False).apply(
        lambda s: s.ewm(halflife=halflife).mean()).reindex(pred.index)


def run_backtest(pred: pd.Series, y: pd.Series, cost_bp: float = 5.0) -> pd.DataFrame:
    """Daily P&L. Weights set at the close of t earn the return from t to t+1.

    cost_bp is charged per unit of one-way turnover, so fully replacing a 50/50
    book costs 2 * cost_bp on that day.
    """
    w = long_short_weights(pred)
    simple = np.expm1(y).unstack("ticker").reindex(index=w.index, columns=w.columns).fillna(0.0)
    gross = (w * simple).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()
    net = gross - turnover * cost_bp / 1e4
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})


def sharpe(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(np.sqrt(TRADING_DAYS) * r.mean() / sd) if sd > 0 else np.nan


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def bootstrap_sharpe_ci(r: np.ndarray, n_boot: int = 2000, block: int = 21, alpha: float = 0.05,
                        seed: int = 0) -> tuple[float, float]:
    """Moving-block bootstrap interval for the annualised Sharpe ratio."""
    r = np.asarray(r, float)
    n = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        sample = np.concatenate([r[s:s + block] for s in starts])[:n]
        out[b] = sharpe(sample)
    return float(np.quantile(out, alpha / 2)), float(np.quantile(out, 1 - alpha / 2))


def performance(bt: pd.DataFrame, col: str = "net") -> dict:
    r = bt[col]
    lo, hi = bootstrap_sharpe_ci(r.to_numpy())
    return {
        "ann_return_pct": 100 * r.mean() * TRADING_DAYS,
        "ann_vol_pct": 100 * r.std() * np.sqrt(TRADING_DAYS),
        "sharpe": sharpe(r),
        "sharpe_lo": lo,
        "sharpe_hi": hi,
        "max_dd_pct": 100 * max_drawdown(r),
        "turnover": bt["turnover"].mean(),
    }
