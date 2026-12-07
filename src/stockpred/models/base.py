from __future__ import annotations

import numpy as np
import pandas as pd


class Standardizer:
    """z-scores features with statistics from the training rows only, then
    clips and fills missing values with 0 (the training mean)."""

    def __init__(self, clip: float = 5.0):
        self.clip = clip

    def fit(self, X: pd.DataFrame) -> "Standardizer":
        self.mean_ = X.mean()
        self.std_ = X.std().replace(0, 1.0).fillna(1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X - self.mean_) / self.std_
        return Z.clip(-self.clip, self.clip).fillna(0.0).to_numpy(dtype=np.float32)


class Model:
    """Every model predicts the volatility-scaled target (target_z)."""

    name = "base"

    def fit(self, panel: pd.DataFrame, fold, features: list[str]) -> "Model":
        raise NotImplementedError

    def predict(self, panel: pd.DataFrame, idx: pd.Index) -> np.ndarray:
        raise NotImplementedError
