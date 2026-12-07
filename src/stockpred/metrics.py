"""Forecast metrics and the significance tests used in the report."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def r2_oos(y: np.ndarray, yhat: np.ndarray) -> float:
    """Out-of-sample R^2 against a forecast of zero (Gu, Kelly & Xiu 2020).

    The usual R^2 compares against the sample mean of the test period, which
    the forecaster could not have known. Zero is the honest benchmark for
    daily returns and also the harder one to beat.
    """
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum(y ** 2)


def hit_rate(y: np.ndarray, yhat: np.ndarray) -> float:
    m = (y != 0) & (yhat != 0)
    return float(np.mean(np.sign(y[m]) == np.sign(yhat[m]))) if m.any() else np.nan


def newey_west_se(x: np.ndarray, lags: int | None = None) -> float:
    """HAC standard error of the mean of x."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    u = x - x.mean()
    s = u @ u / n
    for k in range(1, lags + 1):
        w = 1 - k / (lags + 1)
        s += 2 * w * (u[k:] @ u[:-k]) / n
    return float(np.sqrt(max(s, 0) / n))


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 5) -> tuple[float, float]:
    """DM test that model a has lower expected loss than model b.

    Losses are averaged across stocks within each day first, so the test runs
    on one series of daily loss differences. Same-day errors across stocks are
    strongly correlated and treating them as independent would overstate the
    evidence by a lot. Returns (statistic, one-sided p-value); a negative
    statistic means a is better.
    """
    d = (loss_a - loss_b).groupby(level="date").mean().to_numpy()
    se = newey_west_se(d, lags)
    if se == 0:
        return 0.0, 0.5
    t = d.mean() / se
    return float(t), float(stats.norm.cdf(t))


def daily_ic(df: pd.DataFrame, pred_col: str = "pred", y_col: str = "y", min_names: int = 5) -> pd.Series:
    """Spearman rank correlation between forecast and realised return, computed
    across stocks on each day."""
    def one(g):
        if len(g) < min_names or g[pred_col].nunique() < 2:
            return np.nan
        return stats.spearmanr(g[pred_col], g[y_col]).statistic

    return df.groupby(level="date").apply(one).dropna()


def summarize(df: pd.DataFrame, pred_col: str = "pred", y_col: str = "y") -> dict:
    y, p = df[y_col].to_numpy(), df[pred_col].to_numpy()
    ic = daily_ic(df, pred_col, y_col)
    ic_se = newey_west_se(ic.to_numpy()) if len(ic) > 10 else np.nan
    return {
        "n": len(df),
        "rmse_bp": 1e4 * np.sqrt(np.mean((y - p) ** 2)),
        "mae_bp": 1e4 * np.mean(np.abs(y - p)),
        "r2_oos_pct": 100 * r2_oos(y, p),
        "hit_rate": hit_rate(y, p),
        "ic_mean": ic.mean() if len(ic) else np.nan,
        "ic_t": ic.mean() / ic_se if ic_se and ic_se > 0 else np.nan,
    }
