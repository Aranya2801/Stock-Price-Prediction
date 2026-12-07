from .baselines import HistMeanModel, RidgeModel, ZeroModel, ar_model
from .gbm import LGBMModel
from .neural import SequenceModel


def make_model(name: str, cfg: dict | None = None):
    cfg = cfg or {}
    if name == "zero":
        return ZeroModel()
    if name == "hist_mean":
        return HistMeanModel()
    if name == "ar5":
        return ar_model()
    if name == "ridge":
        return RidgeModel()
    if name == "lgbm":
        return LGBMModel(**cfg)
    if name in ("lstm", "transformer"):
        return SequenceModel(kind=name, **cfg)
    raise ValueError(f"unknown model {name}")


__all__ = ["make_model", "ZeroModel", "HistMeanModel", "RidgeModel", "LGBMModel", "SequenceModel"]
