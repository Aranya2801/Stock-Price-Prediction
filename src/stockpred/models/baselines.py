"""Baselines. Any model worth reporting has to beat these first."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ..features import LAG_COLS
from .base import Model, Standardizer


class ZeroModel(Model):
    """Random walk: tomorrow's expected return is zero."""

    name = "zero"

    def fit(self, panel, fold, features):
        return self

    def predict(self, panel, idx):
        return np.zeros(len(idx))


class HistMeanModel(Model):
    """Each stock's average (scaled) return over its training history."""

    name = "hist_mean"

    def fit(self, panel, fold, features):
        train = panel.loc[fold.train_idx]
        self.means_ = train.groupby(level="ticker")["target_z"].mean()
        self.global_ = train["target_z"].mean()
        return self

    def predict(self, panel, idx):
        tickers = idx.get_level_values("ticker")
        return self.means_.reindex(tickers).fillna(self.global_).to_numpy()


class RidgeModel(Model):
    """Pooled ridge regression. alpha is picked on the validation year, then
    the model is refit on fit + validation."""

    name = "ridge"
    alphas = (1.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)

    def __init__(self, columns: list[str] | None = None, name: str | None = None):
        self.columns = columns
        if name:
            self.name = name

    def fit(self, panel, fold, features):
        cols = self.columns or features
        self.cols_ = cols
        fit_df, val_df = panel.loc[fold.fit_idx], panel.loc[fold.val_idx]
        sc = Standardizer().fit(fit_df[cols])
        Xf, Xv = sc.transform(fit_df[cols]), sc.transform(val_df[cols])
        yf, yv = fit_df["target_z"].to_numpy(), val_df["target_z"].to_numpy()

        scores = {}
        for a in self.alphas:
            m = Ridge(alpha=a).fit(Xf, yf)
            scores[a] = np.mean((m.predict(Xv) - yv) ** 2)
        self.alpha_ = min(scores, key=scores.get)

        train = panel.loc[fold.train_idx]
        self.scaler_ = Standardizer().fit(train[cols])
        self.model_ = Ridge(alpha=self.alpha_).fit(self.scaler_.transform(train[cols]), train["target_z"].to_numpy())
        return self

    def predict(self, panel, idx):
        return self.model_.predict(self.scaler_.transform(panel.loc[idx, self.cols_]))


def ar_model() -> RidgeModel:
    """Linear model on the last five daily returns only."""
    return RidgeModel(columns=LAG_COLS, name="ar5")
