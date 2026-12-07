import numpy as np
import pandas as pd

from stockpred.features import build_panel, feature_columns


def test_target_is_next_day_log_return(prices):
    p = build_panel(prices)
    s = p.xs("S0", level="ticker")
    r = np.log(prices["S0"]["close"]).diff()
    pd.testing.assert_series_equal(s["target"].iloc[:-1], r.shift(-1).iloc[:-1], check_names=False, check_freq=False)
    assert (s["target_date"].iloc[:-1] > s.index[:-1]).all()


def test_no_lookahead(prices):
    """Changing prices from day k on must not change any feature before day k."""
    base = build_panel(prices)
    k = pd.Timestamp("2012-06-01")
    shocked = {}
    rng = np.random.default_rng(1)
    for t, df in prices.items():
        df = df.copy()
        after = df.index >= k
        factor = np.exp(np.cumsum(rng.normal(0, 0.05, after.sum())))
        for col in ["open", "high", "low", "close"]:
            df.loc[after, col] *= factor
        df.loc[after, "volume"] *= 3
        shocked[t] = df
    other = build_panel(shocked)

    cols = feature_columns(base)
    before = base.index.get_level_values("date") < k
    a = base.loc[before, cols]
    b = other.loc[before, cols]
    pd.testing.assert_frame_equal(a, b)

    # the target of the last day before k does depend on k, which is the point
    last = base.index.get_level_values("date")[before].max()
    assert not np.allclose(base.loc[last, "target"], other.loc[last, "target"])


def test_cross_sectional_ranks_are_centred(panel):
    for col in [c for c in panel.columns if c.startswith("cs_")]:
        m = panel[col].groupby(level="date").mean()
        assert m.abs().max() < 0.1
