"""Feature construction.

Rule for everything in here: a feature dated t may only use prices and volume
known at the close of day t. The target is the log return from close t to
close t+1. tests/test_features.py checks this by changing future prices and
making sure no past feature moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LAG_COLS = [f"ret_lag{i}" for i in range(5)]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def stock_features(df: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l, v = (df[k] for k in ["close", "open", "high", "low", "volume"])
    logc = np.log(c)
    r = logc.diff()

    f = pd.DataFrame(index=df.index)
    for i in range(5):
        f[f"ret_lag{i}"] = r.shift(i)

    for n in (5, 21, 63, 252):
        f[f"mom_{n}"] = logc - logc.shift(n)
    # classic 12-1 momentum skips the most recent month
    f["mom_252_21"] = f["mom_252"] - f["mom_21"]

    f["vol_21"] = r.rolling(21).std()
    f["vol_63"] = r.rolling(63).std()
    f["vol_ratio"] = r.rolling(5).std() / f["vol_63"]
    # Parkinson range estimator, less noisy than close-to-close
    f["park_vol_21"] = np.sqrt((np.log(h / l) ** 2).rolling(21).mean() / (4 * np.log(2)))

    f["gap"] = np.log(o / c.shift(1))
    f["intraday"] = np.log(c / o)
    f["close_loc"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5) - 0.5

    f["rsi_14"] = (_rsi(c) - 50) / 50
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26) / c
    f["macd"] = macd
    f["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    f["dist_sma50"] = logc - np.log(c.rolling(50).mean())
    f["dist_sma200"] = logc - np.log(c.rolling(200).mean())
    f["dist_high_252"] = logc - np.log(c.rolling(252).max())

    logv = np.log1p(v)
    f["volume_z"] = (logv - logv.rolling(63).mean()) / logv.rolling(63).std()
    f["dollar_vol"] = np.log1p((c * v).rolling(21).mean())

    f["target"] = r.shift(-1)
    return f


def build_panel(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack per-stock features into one (date, ticker) panel and add market
    and cross-sectional features."""
    parts = []
    for ticker, df in prices.items():
        f = stock_features(df)
        f["ticker"] = ticker
        # date of the return we are trying to predict; needed for purging
        f["target_date"] = pd.Series(df.index, index=df.index).shift(-1)
        parts.append(f)
    panel = pd.concat(parts).reset_index().rename(columns={"index": "date"})
    panel = panel.set_index(["date", "ticker"]).sort_index()

    # equal-weight "market" built from whatever is in the universe that day
    g = panel.groupby(level="date")
    mkt = g["ret_lag0"].mean()
    mkt_feats = pd.DataFrame({
        "mkt_ret": mkt,
        "mkt_mom_21": mkt.rolling(21).sum(),
        "mkt_vol_21": mkt.rolling(21).std(),
    })
    panel = panel.join(mkt_feats, on="date")
    panel["excess_lag0"] = panel["ret_lag0"] - panel["mkt_ret"]

    # cross-sectional ranks of a few signals, scaled to [-0.5, 0.5]
    for col in ["mom_21", "mom_252_21", "vol_63", "ret_lag0"]:
        panel[f"cs_{col}"] = g[col].rank(pct=True) - 0.5

    return panel


def feature_columns(panel: pd.DataFrame) -> list[str]:
    skip = {"target", "target_date", "target_z", "scale"}
    return [c for c in panel.columns if c not in skip]


def add_scaled_target(panel: pd.DataFrame, clip: float = 5.0) -> pd.DataFrame:
    """Models are trained on returns divided by trailing volatility.

    Raw daily returns are dominated by a handful of high-volatility names and
    days (NFLX earnings, March 2020). Dividing by vol_63, which is known at t,
    puts every stock on a similar scale. Forecasts are multiplied back before
    evaluation, so all reported metrics are on plain returns.
    """
    panel = panel.copy()
    panel["scale"] = panel["vol_63"].clip(lower=0.005)
    panel["target_z"] = (panel["target"] / panel["scale"]).clip(-clip, clip)
    return panel
