import numpy as np
import pytest

from stockpred.features import feature_columns
from stockpred.models import make_model
from stockpred.splits import walk_forward


@pytest.mark.parametrize("name,cfg", [
    ("zero", {}), ("hist_mean", {}), ("ar5", {}), ("ridge", {}),
    ("lgbm", {"max_rounds": 50}),
    ("lstm", {"epochs": 1, "seeds": (0,)}),
    ("transformer", {"epochs": 1, "seeds": (0,), "seq_len": 8}),
])
def test_model_fits_and_predicts(panel, name, cfg):
    fold = walk_forward(panel, 2014, 2014, val_days=126, min_train_years=3)[0]
    model = make_model(name, cfg).fit(panel, fold, feature_columns(panel))
    pred = model.predict(panel, fold.test_idx)
    assert pred.shape == (len(fold.test_idx),)
    assert np.isfinite(pred).all()
