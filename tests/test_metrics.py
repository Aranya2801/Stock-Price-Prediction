import numpy as np
import pandas as pd

from stockpred.metrics import daily_ic, diebold_mariano, hit_rate, newey_west_se, r2_oos


def _panel(n_days=500, n_names=10, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=n_days), range(n_names)],
                                     names=["date", "ticker"])
    signal = rng.normal(0, 1, len(idx))
    y = 0.1 * signal + rng.normal(0, 1, len(idx))
    return pd.DataFrame({"y": y, "signal": signal}, index=idx)


def test_r2_oos_reference_points():
    y = np.array([0.01, -0.02, 0.005])
    assert r2_oos(y, y) == 1.0
    assert r2_oos(y, np.zeros(3)) == 0.0
    assert r2_oos(y, -y) < 0


def test_hit_rate_ignores_zeros():
    assert hit_rate(np.array([1, -1, 0, 1]), np.array([1, 1, 1, 0])) == 0.5


def test_newey_west_matches_iid_se():
    x = np.random.default_rng(0).normal(size=20_000)
    iid = x.std() / np.sqrt(len(x))
    assert abs(newey_west_se(x) / iid - 1) < 0.1


def test_dm_prefers_informative_forecast():
    df = _panel()
    good = (df["y"] - 0.1 * df["signal"]) ** 2
    zero = df["y"] ** 2
    stat, p = diebold_mariano(good, zero)
    assert stat < 0 and p < 0.05
    stat2, p2 = diebold_mariano(zero, good)
    assert stat2 > 0 and p2 > 0.95


def test_ic_positive_for_signal():
    df = _panel().rename(columns={"signal": "pred"})
    assert daily_ic(df).mean() > 0.05
