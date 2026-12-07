"""Walk-forward training. Writes one CSV of out-of-sample forecasts per model
to results/predictions/.

    python scripts/run_experiment.py                      # every model in the config
    python scripts/run_experiment.py --models ridge lgbm
    python scripts/run_experiment.py --years 2020 2021    # quick check
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stockpred.models import SequenceModel, make_model  # noqa: E402
from stockpred.pipeline import prepare_panel  # noqa: E402
from stockpred.splits import walk_forward  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--years", nargs="*", type=int)
    ap.add_argument("--out", default="results/predictions")
    ap.add_argument("--fresh", action="store_true", help="ignore folds cached by an earlier run")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "logs").mkdir(exist_ok=True)

    panel, features = prepare_panel(cfg)
    folds = walk_forward(panel, cfg["first_test_year"], cfg["last_test_year"], cfg["val_days"])
    if args.years:
        folds = [f for f in folds if f.year in args.years]
    print(f"panel: {len(panel):,} rows, {panel.index.get_level_values('ticker').nunique()} stocks, "
          f"{len(features)} features, {len(folds)} folds")

    for name in args.models or cfg["models"]:
        params = (cfg.get("model_params") or {}).get(name) or {}
        if "seeds" in params:
            params = {**params, "seeds": tuple(params["seeds"])}
        rows, extra, log = [], [], []
        t0 = time.time()
        cache = out / "folds" / name
        cache.mkdir(parents=True, exist_ok=True)
        for fold in folds:
            done = cache / f"{fold.year}.pkl"
            if done.exists() and not args.fresh:
                # finished in an earlier run, e.g. before a crash
                part = pd.read_pickle(done)
                rows.append(part["pred"])
                if part["extra"] is not None:
                    extra.append(part["extra"])
                log.append(part["log"])
                print(f"  {name:12s} {fold.year}  cached")
                continue

            tf = time.time()
            model = make_model(name, params).fit(panel, fold, features)
            test = panel.loc[fold.test_idx]
            pred_z = model.predict(panel, fold.test_idx)
            pred_df = pd.DataFrame({
                "y": test["target"].to_numpy(),
                "pred": pred_z * test["scale"].to_numpy(),
                "pred_z": pred_z,
                "year": fold.year,
            }, index=fold.test_idx)

            entry = {"year": fold.year, "n_fit": len(fold.fit_idx), "n_test": len(fold.test_idx),
                     "seconds": round(time.time() - tf, 1)}
            fold_extra = None
            if hasattr(model, "alpha_"):
                entry["alpha"] = model.alpha_
            if hasattr(model, "best_iter_"):
                entry["rounds"] = model.best_iter_
                fold_extra = pd.Series(model.importance(), name=fold.year)
            if isinstance(model, SequenceModel):
                entry["epochs"] = [len(h) for h in model.history_]
                per_seed = model.predict_per_seed(panel, fold.test_idx) * test["scale"].to_numpy()
                fold_extra = pd.DataFrame(per_seed.T, index=fold.test_idx,
                                          columns=[f"seed{s}" for s in model.seeds])
            pd.to_pickle({"pred": pred_df, "extra": fold_extra, "log": entry}, done)
            rows.append(pred_df)
            if fold_extra is not None:
                extra.append(fold_extra)
            log.append(entry)
            print(f"  {name:12s} {fold.year}  {entry}", flush=True)

        if args.years:
            continue  # partial run, only the per-fold cache is written
        preds = pd.concat(rows)
        preds.to_csv(out / f"{name}.csv.gz", float_format="%.6g")
        if extra and isinstance(extra[0], pd.Series):
            pd.concat(extra, axis=1).to_csv(out.parent / "tables" / "lgbm_importance_by_year.csv", float_format="%.5f")
        elif extra:
            pd.concat(extra).to_csv(out / f"{name}_seeds.csv.gz", float_format="%.6g")
        json.dump(log, open(out.parent / "logs" / f"{name}.json", "w"), indent=1)
        print(f"{name}: done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
