import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def fake_prices(n_stocks=8, start="2008-01-01", end="2015-12-31", seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    out = {}
    for i in range(n_stocks):
        r = rng.normal(0.0003, 0.02, len(dates))
        close = 50 * np.exp(np.cumsum(r))
        open_ = close * np.exp(rng.normal(0, 0.005, len(dates)))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.01, len(dates))))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.01, len(dates))))
        vol = rng.lognormal(15, 0.3, len(dates))
        out[f"S{i}"] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                                    index=pd.DatetimeIndex(dates, name="date"))
    return out


@pytest.fixture(scope="session")
def prices():
    return fake_prices()


@pytest.fixture(scope="session")
def panel(prices):
    from stockpred.features import add_scaled_target, build_panel
    from stockpred.pipeline import WARMUP_COLS

    p = build_panel(prices).dropna(subset=WARMUP_COLS)
    return add_scaled_target(p)
