"""Download daily prices into data/raw/.

    python scripts/download_data.py                 # tickers from configs/default.yaml
    python scripts/download_data.py --source yahoo  # use yfinance instead
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stockpred.data import clean, download_pubmarks, download_yahoo, find_suspicious_jumps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--source", choices=["pubmarks", "yahoo"], default="pubmarks")
    ap.add_argument("--start-year", type=int, default=2004)
    ap.add_argument("--end-year", type=int, default=2026)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    out = Path(cfg["data_dir"])
    out.mkdir(parents=True, exist_ok=True)

    for t in cfg["tickers"]:
        if args.source == "pubmarks":
            df = download_pubmarks(t, args.start_year, args.end_year)
        else:
            df = download_yahoo(t, f"{args.start_year}-01-01")
        df = clean(df)
        df.to_csv(out / f"{t}.csv")
        jumps = find_suspicious_jumps(df)
        note = f"  check: {', '.join(str(d.date()) for d in jumps.index)}" if len(jumps) else ""
        print(f"{t:6s} {df.index[0].date()} -> {df.index[-1].date()}  {len(df):5d} rows{note}")


if __name__ == "__main__":
    main()
