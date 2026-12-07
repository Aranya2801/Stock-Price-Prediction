from __future__ import annotations

import pandas as pd

from .data import load_universe
from .features import add_scaled_target, build_panel, feature_columns

# a row is only used once every feature has a full lookback window
WARMUP_COLS = ["mom_252", "dist_sma200", "dist_high_252", "vol_63", "volume_z"]


def prepare_panel(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    prices = load_universe(cfg["data_dir"], cfg["tickers"], cfg["start"], cfg.get("end"))
    panel = build_panel(prices)
    panel = panel.dropna(subset=WARMUP_COLS)
    panel = add_scaled_target(panel)
    return panel, feature_columns(panel)
