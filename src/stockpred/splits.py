"""Walk-forward splits.

Expanding training window, refit once per calendar year, test on the next
year. A training row is only kept if the return it predicts was realised
before the test year starts (the "purge"), otherwise the last training row's
target is the first test day's return.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    year: int
    fit_idx: pd.Index
    val_idx: pd.Index
    test_idx: pd.Index

    @property
    def train_idx(self) -> pd.Index:
        """fit + validation, for models that don't early-stop"""
        return self.fit_idx.append(self.val_idx)


def walk_forward(panel: pd.DataFrame, first_test_year: int, last_test_year: int,
                 val_days: int = 252, min_train_years: int = 5) -> list[Fold]:
    dates = panel.index.get_level_values("date")
    target_dates = pd.to_datetime(panel["target_date"])
    usable = panel["target"].notna().to_numpy()
    first_date = dates.min()

    folds = []
    for year in range(first_test_year, last_test_year + 1):
        test_start = pd.Timestamp(year, 1, 1)
        test_end = pd.Timestamp(year + 1, 1, 1)
        if (test_start - first_date).days < 365 * min_train_years:
            continue

        train_mask = np.asarray(target_dates < test_start) & usable
        test_mask = np.asarray((dates >= test_start) & (dates < test_end)) & usable
        if not test_mask.any():
            continue

        # last val_days trading days of the training window are held out for
        # early stopping, with the same purge between fit and val parts
        train_dates = pd.DatetimeIndex(sorted(set(dates[train_mask])))
        val_start = train_dates[-val_days]
        fit_mask = train_mask & np.asarray(target_dates < val_start)
        val_mask = train_mask & np.asarray(dates >= val_start)

        folds.append(Fold(year, panel.index[fit_mask], panel.index[val_mask], panel.index[test_mask]))
    return folds
