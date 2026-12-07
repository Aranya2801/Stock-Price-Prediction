"""Builds every table and figure in results/ from the saved forecasts.

    python scripts/evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stockpred.backtest import performance, run_backtest, smooth_forecast  # noqa: E402
from stockpred.data import load_universe  # noqa: E402
from stockpred.metrics import daily_ic, diebold_mariano, summarize  # noqa: E402
from stockpred.pipeline import prepare_panel  # noqa: E402

ORDER = ["zero", "hist_mean", "ar5", "ridge", "lgbm", "lstm", "transformer", "ensemble"]
ENSEMBLE_OF = ["ridge", "lgbm", "lstm", "transformer"]
# fixed colour per model, so a model looks the same in every figure
COLORS = {"ridge": "#257de0", "lgbm": "#f47230", "lstm": "#00b894", "transformer": "#6a4ce2",
          "ensemble": "#ec4647", "ar5": "#f2a600", "hist_mean": "#ee7fac", "zero": "#8c8c8c"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "legend.frameon": False, "lines.linewidth": 1.6, "axes.axisbelow": True,
})


def load_predictions(pred_dir: Path, scale: pd.Series) -> dict[str, pd.DataFrame]:
    preds = {}
    for name in ORDER:
        f = pred_dir / f"{name}.csv.gz"
        if f.exists():
            preds[name] = pd.read_csv(f, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
    members = [m for m in ENSEMBLE_OF if m in preds]
    if len(members) >= 2:
        # average the volatility-scaled forecasts, then scale back
        base = preds[members[0]]
        z = sum(preds[m]["pred_z"] for m in members) / len(members)
        preds["ensemble"] = pd.DataFrame({"y": base["y"], "pred": z * scale.reindex(base.index),
                                          "pred_z": z, "year": base["year"]})
    return preds


def forecast_table(preds):
    rows = []
    zero_loss = preds["zero"]["y"] ** 2
    for name, df in preds.items():
        row = {"model": name, **summarize(df)}
        loss = (df["y"] - df["pred"]) ** 2
        row["dm_vs_zero"], row["dm_p"] = diebold_mariano(loss, zero_loss) if name != "zero" else (np.nan, np.nan)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def by_year(preds, fn):
    out = {}
    for name, df in preds.items():
        out[name] = df.groupby("year").apply(fn)
    return pd.DataFrame(out)


def backtest_tables(preds, costs):
    rows, pnl = [], {}
    for name, df in preds.items():
        if name == "zero":
            continue
        for c in costs:
            bt = run_backtest(df["pred"], df["y"], cost_bp=c)
            rows.append({"model": name, "cost_bp": c, **performance(bt)})
            if c == 5:
                pnl[name] = bt["net"]
    return pd.DataFrame(rows).set_index(["model", "cost_bp"]), pd.DataFrame(pnl)


def turnover_sensitivity(preds, models=("ridge", "lgbm", "lstm", "transformer", "ensemble"),
                         halflives=(0, 2, 5, 10, 20), cost_bp=5.0):
    rows = []
    for name in models:
        if name not in preds:
            continue
        df = preds[name]
        for hl in halflives:
            p = smooth_forecast(df["pred"], hl)
            bt = run_backtest(p, df["y"], cost_bp=cost_bp)
            ic = daily_ic(pd.DataFrame({"pred": p, "y": df["y"]})).mean()
            rows.append({"model": name, "halflife": hl, "ic_mean": ic, **performance(bt)})
    return pd.DataFrame(rows).set_index(["model", "halflife"])


def calibration(df, n=5):
    """Average realised return in each quintile of the forecast, within each day."""
    d = df.copy()
    d["bucket"] = d.groupby(level="date")["pred"].rank(pct=True).mul(n).apply(np.ceil).clip(1, n)
    return d.groupby("bucket")["y"].agg(["mean", "count"]).assign(mean_bp=lambda x: 1e4 * x["mean"])


def price_level_trap(cfg, start="2014-01-01"):
    """R^2 of 'tomorrow's close = today's close' on price levels vs on returns.

    This is the number most stock prediction notebooks end up reporting
    (a model fit on min-max scaled prices with R^2 around 0.99) without
    checking whether it beats doing nothing.
    """
    prices = load_universe(cfg["data_dir"], cfg["tickers"], cfg["start"], cfg.get("end"))
    rows = []
    for t, df in prices.items():
        c = df["close"].loc[start:]
        y, yhat = c.iloc[1:].to_numpy(), c.iloc[:-1].to_numpy()
        r2_price = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
        r = np.diff(np.log(c.to_numpy()))
        rows.append({"ticker": t, "r2_price_level_naive": r2_price,
                     "r2_returns_naive": 1 - np.sum(r ** 2) / np.sum((r - r.mean()) ** 2)})
    return pd.DataFrame(rows).set_index("ticker")


def fig_cum_pnl(pnl, path):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name in pnl.columns:
        if name not in COLORS or name in ("hist_mean", "ar5"):
            continue
        lw = 2.2 if name == "ensemble" else 1.4
        ax.plot(pnl.index, pnl[name].cumsum() * 100, color=COLORS[name], lw=lw, label=name)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_ylabel("cumulative return, %  (sum of daily)")
    ax.set_title("Long-short top/bottom third, 5 bp per side", loc="left", fontsize=10)
    ax.legend(ncol=5, loc="upper left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_turnover(sens, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for name in sens.index.get_level_values("model").unique():
        d = sens.loc[name]
        axes[0].plot(d.index, d["turnover"], marker="o", ms=4, color=COLORS[name], label=name)
        axes[1].plot(d.index, d["sharpe"], marker="o", ms=4, color=COLORS[name], label=name)
    axes[0].set_ylabel("daily one-way turnover")
    axes[1].set_ylabel("net Sharpe at 5 bp")
    axes[1].axhline(0, color="#666666", lw=0.8)
    for ax in axes:
        ax.set_xlabel("forecast smoothing half-life, days")
    axes[0].set_title("Smoothing the forecast cuts trading...", loc="left", fontsize=10)
    axes[1].set_title("...and helps net returns, within the noise", loc="left", fontsize=10)
    axes[0].legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_ic_by_year(ic, path):
    cols = [c for c in ["ridge", "lgbm", "lstm", "transformer", "ensemble"] if c in ic.columns]
    years = ic.index.to_numpy()
    w = 0.8 / len(cols)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for i, c in enumerate(cols):
        ax.bar(years + (i - (len(cols) - 1) / 2) * w, ic[c] * 100, width=w * 0.9,
               color=COLORS[c], label=c, linewidth=0)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_ylabel("mean daily rank IC, %")
    ax.set_xticks(years)
    ax.set_title("Cross-sectional information coefficient by test year", loc="left", fontsize=10)
    ax.legend(ncol=5, loc="upper left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_calibration(cal, name, path):
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.bar(cal.index, cal["mean_bp"], color=COLORS.get(name, "#257de0"), width=0.7, linewidth=0)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.set_xlabel("forecast quintile (within each day), 1 = most bearish")
    ax.set_ylabel("mean next-day return, bp")
    ax.set_xticks(cal.index)
    ax.set_title(f"{name}: realised return by forecast quintile", loc="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def fig_importance(imp, path, top=15):
    m = imp.mean(axis=1).sort_values()
    m = m.iloc[-top:]
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    ax.barh(m.index, m.to_numpy() * 100, color=COLORS["lgbm"], height=0.7, linewidth=0)
    ax.set_xlabel("share of total split gain, % (mean over folds)")
    ax.set_title("LightGBM feature importance", loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
    fig.savefig(path)
    plt.close(fig)


def fig_price_trap(cfg, path, ticker="AAPL", start="2024-06-01", end="2024-09-30"):
    df = load_universe(cfg["data_dir"], [ticker], cfg["start"], cfg.get("end"))[ticker]
    c = df["close"].loc[start:end]
    r = np.log(c).diff()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.9))
    ax = axes[0]
    ax.plot(c.index, c, color="#333333", lw=1.4, label="actual close")
    ax.plot(c.index, c.shift(1), color=COLORS["ridge"], lw=1.4, ls="--", label="forecast = yesterday's close")
    ax.set_title(f"{ticker} price level: looks like a great fit", loc="left", fontsize=10)
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.bar(r.index, r * 100, color="#333333", width=0.8, linewidth=0, label="actual return")
    ax.axhline(0, color=COLORS["ridge"], lw=1.4, ls="--", label="same forecast, as a return (0)")
    ax.set_title("Same forecast on returns: no information", loc="left", fontsize=10)
    ax.set_ylabel("daily log return, %")
    ax.legend(fontsize=8, loc="upper right")
    for ax in axes:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.savefig(path)
    plt.close(fig)


def fig_seed_spread(seed_ic, path):
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for i, (name, vals) in enumerate(seed_ic.items()):
        # small vertical offsets so seeds with nearly equal IC don't hide each other
        offsets = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(vals * 100, i + offsets, color=COLORS[name], s=40, zorder=3,
                   edgecolor="white", linewidth=1.5)
    ax.set_yticks(range(len(seed_ic)))
    ax.set_yticklabels(list(seed_ic))
    ax.set_ylim(-0.7, len(seed_ic) - 0.3)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_xlabel("full-period mean rank IC, % (one dot per seed)")
    ax.set_title("Same network, different random seed", loc="left", fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    res = Path(args.results)
    tables, figs = res / "tables", res / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    panel, _ = prepare_panel(cfg)
    preds = load_predictions(res / "predictions", panel["scale"])
    print("models:", ", ".join(preds))

    ft = forecast_table(preds)
    up = preds["zero"]["y"]
    ft.attrs["always_up_hit_rate"] = float((up[up != 0] > 0).mean())
    ft.to_csv(tables / "forecast_metrics.csv", float_format="%.4f")
    print(ft.round(4).to_string())
    print("hit rate of 'always up':", round(ft.attrs["always_up_hit_rate"], 4))

    ic_year = by_year(preds, lambda g: daily_ic(g).mean())
    ic_year.to_csv(tables / "ic_by_year.csv", float_format="%.4f")
    r2_year = by_year(preds, lambda g: 100 * (1 - ((g.y - g.pred) ** 2).sum() / (g.y ** 2).sum()))
    r2_year.to_csv(tables / "r2_oos_pct_by_year.csv", float_format="%.4f")

    bt, pnl = backtest_tables(preds, cfg["costs_bp"])
    bt.to_csv(tables / "backtest.csv", float_format="%.4f")
    print(bt.round(3).to_string())

    # reference: equal-weight buy and hold of the same 18 stocks. Survivorship
    # makes this look far better than it would have been in real time.
    ew = np.expm1(preds["zero"]["y"]).groupby(level="date").mean()
    ew_perf = {"ann_return_pct": 100 * ew.mean() * 252, "sharpe": float(np.sqrt(252) * ew.mean() / ew.std())}
    json.dump({"always_up_hit_rate": ft.attrs["always_up_hit_rate"], "equal_weight_buy_hold": ew_perf},
              open(tables / "reference_numbers.json", "w"), indent=1)

    sens = turnover_sensitivity(preds)
    sens.to_csv(tables / "turnover_sensitivity_5bp.csv", float_format="%.4f")
    print(sens[["ic_mean", "sharpe", "sharpe_lo", "sharpe_hi", "turnover"]].round(3).to_string())

    best = ft.drop(index=["zero"]).sort_values("ic_mean").index[-1]
    cal = calibration(preds[best])
    cal.to_csv(tables / f"calibration_{best}.csv", float_format="%.6f")

    trap = price_level_trap(cfg)
    trap.to_csv(tables / "price_level_trap.csv", float_format="%.4f")
    print("naive persistence, mean R^2 on price levels:", round(trap["r2_price_level_naive"].mean(), 4))

    seed_ic = {}
    for name in ["lstm", "transformer"]:
        f = res / "predictions" / f"{name}_seeds.csv.gz"
        if f.exists():
            s = pd.read_csv(f, parse_dates=["date"]).set_index(["date", "ticker"]).sort_index()
            y = preds[name]["y"].reindex(s.index)
            seed_ic[name] = np.array([daily_ic(pd.DataFrame({"pred": s[c], "y": y})).mean() for c in s.columns])
    if seed_ic:
        pd.DataFrame(seed_ic).to_csv(tables / "neural_seed_ic.csv", float_format="%.5f")

    fig_cum_pnl(pnl, figs / "cumulative_pnl.png")
    fig_ic_by_year(ic_year, figs / "ic_by_year.png")
    fig_turnover(sens, figs / "turnover_sensitivity.png")
    fig_calibration(cal, best, figs / "calibration.png")
    fig_price_trap(cfg, figs / "price_level_trap.png")
    imp_path = tables / "lgbm_importance_by_year.csv"
    if imp_path.exists():
        fig_importance(pd.read_csv(imp_path, index_col=0), figs / "lgbm_importance.png")
    if seed_ic:
        fig_seed_spread(seed_ic, figs / "neural_seed_spread.png")


if __name__ == "__main__":
    main()
