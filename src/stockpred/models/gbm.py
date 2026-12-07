from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .base import Model

# Deliberately conservative. Shallow trees, big leaves and strong L2, because
# with daily returns anything more flexible just memorises noise. These were
# set once before looking at the test years and not tuned afterwards.
DEFAULT_PARAMS = dict(
    objective="regression",
    learning_rate=0.02,
    num_leaves=15,
    max_depth=4,
    min_data_in_leaf=500,
    feature_fraction=0.7,
    bagging_fraction=0.7,
    bagging_freq=1,
    lambda_l2=10.0,
    verbose=-1,
    num_threads=2,
)


class LGBMModel(Model):
    name = "lgbm"

    def __init__(self, params: dict | None = None, max_rounds: int = 2000, seed: int = 0):
        self.params = {**DEFAULT_PARAMS, **(params or {}), "seed": seed}
        self.max_rounds = max_rounds

    def fit(self, panel, fold, features):
        self.cols_ = features
        fit_df, val_df = panel.loc[fold.fit_idx], panel.loc[fold.val_idx]
        dfit = lgb.Dataset(fit_df[features], fit_df["target_z"])
        dval = lgb.Dataset(val_df[features], val_df["target_z"], reference=dfit)
        probe = lgb.train(self.params, dfit, self.max_rounds, valid_sets=[dval],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        # refit on everything up to the purge line with a slightly longer run,
        # since there is ~1 more year of data than when the stop was chosen
        self.best_iter_ = max(int(probe.best_iteration * 1.1), 20)
        train = panel.loc[fold.train_idx]
        self.model_ = lgb.train(self.params, lgb.Dataset(train[features], train["target_z"]), self.best_iter_)
        return self

    def predict(self, panel, idx):
        return self.model_.predict(panel.loc[idx, self.cols_])

    def importance(self) -> dict[str, float]:
        gain = self.model_.feature_importance("gain")
        return dict(zip(self.cols_, gain / max(gain.sum(), 1e-12)))
