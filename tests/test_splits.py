import pandas as pd

from stockpred.splits import walk_forward


def test_purge_and_ordering(panel):
    folds = walk_forward(panel, 2013, 2015, val_days=126, min_train_years=3)
    assert [f.year for f in folds] == [2013, 2014, 2015]
    for f in folds:
        start = pd.Timestamp(f.year, 1, 1)
        train_targets = pd.to_datetime(panel.loc[f.train_idx, "target_date"])
        assert train_targets.max() < start
        test_dates = f.test_idx.get_level_values("date")
        assert test_dates.min() >= start and test_dates.max() < pd.Timestamp(f.year + 1, 1, 1)

        fit_targets = pd.to_datetime(panel.loc[f.fit_idx, "target_date"])
        val_dates = f.val_idx.get_level_values("date")
        assert fit_targets.max() < val_dates.min()
        assert len(f.fit_idx.intersection(f.val_idx)) == 0
        assert len(f.train_idx.intersection(f.test_idx)) == 0


def test_training_window_expands(panel):
    folds = walk_forward(panel, 2013, 2015, val_days=126, min_train_years=3)
    sizes = [len(f.train_idx) for f in folds]
    assert sizes == sorted(sizes)
