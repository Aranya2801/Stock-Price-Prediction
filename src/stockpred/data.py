"""Loading daily OHLCV data.

Two sources are supported:

* ``pubmarks`` - per-year CSV files from github.com/Pubmarks/datasets. No API
  key, and it is what I used for the numbers in the README.
* ``yahoo`` - yfinance. Handy, but Yahoo changes its endpoints often enough
  that I didn't want the experiments to depend on it.

Everything ends up as ``data/raw/<TICKER>.csv`` with columns
date, open, high, low, close, volume.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

PUBMARKS_URL = "https://raw.githubusercontent.com/Pubmarks/datasets/main/data/stocks/{ticker}/{year}/ohlcv.csv"
COLUMNS = ["open", "high", "low", "close", "volume"]


def _fetch_text(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return resp.read().decode()
    except Exception:
        return None


def download_pubmarks(ticker: str, start_year: int, end_year: int) -> pd.DataFrame:
    frames = []
    for year in range(start_year, end_year + 1):
        text = _fetch_text(PUBMARKS_URL.format(ticker=ticker, year=year))
        if text and text.startswith("date"):
            frames.append(pd.read_csv(io.StringIO(text)))
    if not frames:
        raise RuntimeError(f"no data found for {ticker}")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df.drop_duplicates("date").sort_values("date").set_index("date")[COLUMNS]


def download_yahoo(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    # use split/dividend adjusted prices, scaling open/high/low by the same factor
    factor = df["adj close"] / df["close"]
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col] * factor
    df.index.name = "date"
    return df[COLUMNS]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated()].sort_index()
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    # a few rows in older data have high < low or a zero open
    df.loc[df["open"] <= 0, "open"] = df["close"]
    hi = df[["open", "high", "low", "close"]].max(axis=1)
    lo = df[["open", "high", "low", "close"]].min(axis=1)
    df["high"], df["low"] = hi, lo
    df["volume"] = df["volume"].clip(lower=0)
    return df


def find_suspicious_jumps(df: pd.DataFrame, threshold: float = 0.6) -> pd.Series:
    """Daily log moves bigger than ``threshold``.

    Unadjusted stock splits show up as -0.69 (2:1), -1.1 (3:1) and so on. Real
    moves of that size do happen (AAPL on 2000-09-29 is a genuine -52%), so
    this only flags rows to look at by hand.
    """
    r = np.log(df["close"]).diff()
    return r[r.abs() > threshold]


def load_universe(data_dir: str | Path, tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    out = {}
    for t in tickers:
        path = data_dir / f"{t}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing, run scripts/download_data.py first")
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        df = clean(df).loc[start:end]
        if len(df) > 300:
            out[t] = df
    return out
