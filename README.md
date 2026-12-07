# Stock price prediction: how much of tomorrow's return can a model forecast?

Most stock prediction projects train an LSTM on closing prices, plot the forecast
on top of the real price, and report an R² of 0.99. I wanted to know what is left
once the evaluation is done properly: predict returns instead of prices, train only
on the past, compare against a forecast of zero, and pay trading costs.

This repo runs seven models (from "always predict zero" up to an LSTM and a
Transformer) through the same walk-forward test on 18 large US tech stocks from
2014 to 2026, about 56,000 stock-days that no model saw during training.

Short version of what I found:

- No model forecasts the size of tomorrow's return better than zero in a
  statistically meaningful way. The best out-of-sample R² is +0.25% (an average
  of four models) and a Diebold-Mariano test can't separate it from zero
  (p = 0.15).
- Ranking stocks against each other works a little. The ensemble's daily rank
  correlation with realised returns is 2.9% (Newey-West t = 5.8), and its top
  quintile beats its bottom quintile by about 12.6 bp a day.
- That edge is smaller than trading costs. A daily long-short portfolio has a
  Sharpe ratio of 1.25 before costs and 0.26 at 5 bp per trade, with a 95%
  interval that includes zero.
- Deep models did not beat ridge regression by a margin that matters, and their
  results move a lot with the random seed.

![Long-short performance](results/figures/cumulative_pnl.png)

## Why returns and not prices

![Price-level trap](results/figures/price_level_trap.png)

Forecasting tomorrow's close as today's close gets an R² of 0.998 on the price
level for these stocks, averaged over the test years
([table](results/tables/price_level_trap.csv)). That forecast knows nothing. A
neural network trained on min-max scaled prices learns roughly the same thing,
which is why its plot looks perfect and why the high R² means very little. The
question worth asking is whether a model can say anything about the change, so
every model here predicts the next-day log return and is scored against a
forecast of zero.

## Setup

### Data

Daily OHLCV for AAPL, MSFT, NVDA, GOOG, META, TSLA, NFLX, ADBE, CRM,
INTU, ACN, QCOM, LRCX, TSM, SAP, RMD, DELL and UBER, from 2005 (or listing) to
December 2026. Prices come from the [Pubmarks datasets](https://github.com/Pubmarks/datasets)
repo, with yfinance as an alternative source. They are split-adjusted, not
dividend-adjusted.

### Target

Log return from the close of day t to the close of day t+1. Models
are trained on this return divided by the stock's trailing 63-day volatility, so
that NFLX earnings days and March 2020 don't dominate the loss. Forecasts are
scaled back before scoring.

### Features

33 features, all known at the close of day t (`src/stockpred/features.py`):
the last five daily returns; momentum over 5, 21, 63 and 252 days and 12-1
momentum; close-to-close and Parkinson volatility; overnight gap, intraday
return and where the close sits in the day's range; RSI, MACD, distance from the
50/200-day averages and the 52-week high; volume z-score and dollar volume;
equal-weight market return, momentum and volatility; and cross-sectional ranks
of a few of these.

### Models

| name | what it is |
|---|---|
| `zero` | forecast is 0 every day (random walk) |
| `hist_mean` | each stock's average past return |
| `ar5` | ridge regression on the last 5 returns |
| `ridge` | ridge regression on all features |
| `lgbm` | LightGBM, shallow trees, heavy regularisation |
| `lstm` | 1-layer LSTM (32 units) over the last 32 days of features, 3 seeds averaged |
| `transformer` | 2-layer Transformer encoder (d=32, 4 heads) over the same windows, 3 seeds averaged |
| `ensemble` | mean of the ridge, LightGBM, LSTM and Transformer forecasts |

All models are pooled across stocks (one set of weights for all 18).

### Walk-forward protocol

For each test year from 2014 to 2026, train on every
earlier year and test on that year. The last 252 trading days of the training
window are held out to pick ridge's alpha, LightGBM's number of trees and the
neural nets' stopping epoch. Rows whose target falls inside the next period are
purged at every boundary. Hyperparameters were set once and never changed after
looking at test results. More detail in [docs/notes.md](docs/notes.md).

### Metrics

- RMSE and MAE in basis points
- out-of-sample R² against a zero forecast (Gu, Kelly and Xiu 2020)
- hit rate (share of days where the sign is right)
- daily cross-sectional Spearman rank IC, with a Newey-West t-stat
- Diebold-Mariano test against zero, run on the daily average of squared-error
  differences, since errors on the same day are correlated across stocks
- a long-short backtest: each day buy the top third of stocks by forecast and
  short the bottom third, equal weights, dollar neutral. Costs of 0, 5 and 10 bp
  are charged on one-way turnover. Sharpe ratios come with 95% moving-block
  bootstrap intervals.

## Results

### Forecast accuracy

Test period 2014-01-02 to 2026-12-03, 55,988 stock-days
([full table](results/tables/forecast_metrics.csv)).

| model | RMSE (bp) | R² vs zero | hit rate | rank IC | IC t-stat | DM p-value |
|---|---|---|---|---|---|---|
| zero | 236.33 | 0 | - | - | - | - |
| hist_mean | 236.25 | 0.07% | 52.7% | 0.4% | 0.9 | 0.23 |
| ar5 | 236.24 | 0.08% | 52.5% | 1.7% | 3.5 | 0.29 |
| ridge | 236.37 | -0.03% | 52.1% | 2.4% | 4.9 | 0.55 |
| lgbm | 236.20 | 0.12% | 51.8% | 1.8% | 3.6 | 0.33 |
| lstm | 236.33 | 0.00% | 51.2% | 2.6% | 5.4 | 0.50 |
| transformer | 236.27 | 0.05% | 51.8% | 2.1% | 4.1 | 0.42 |
| ensemble | 236.04 | 0.25% | 51.9% | 2.9% | 5.8 | 0.15 |

Some things to notice:

1. RMSE barely moves. The best model improves on "predict zero" by 0.3 bp out
   of 236. Daily returns are mostly noise and the R² numbers say the same thing.
2. Every hit rate is at or below 52.7%, which is what you get by predicting "up"
   every day on this sample. A 52% directional accuracy, which plenty of papers
   and repos report as a success, is below the base rate here.
3. 2022 is the worst year for every model (R² between -0.7% and -1.7%,
   [by year](results/tables/r2_oos_pct_by_year.csv)). The models learned from a
   decade in which these stocks mostly went up, then an equal-weight basket of
   them fell about 40%.
4. Rank IC is where the models do show something. They can't say how much a
   stock will move, but they are slightly better than chance at saying which
   stocks will do better than the others tomorrow.

![IC by year](results/figures/ic_by_year.png)

The IC is positive in most years for most models, though it is small and
uneven, and no single model is best every year. The ensemble has the highest IC
over the full period.

![Calibration](results/figures/calibration.png)

Within each day, the stocks the ensemble likes most go on to earn more than
the ones it likes least, in order across all five quintiles. All quintiles are
positive because these stocks went up a lot over the period.

### Trading on it

Annualised, daily rebalanced, 50% long and 50% short ([full table](results/tables/backtest.csv)):

| model | Sharpe, no costs | Sharpe, 5 bp | 95% CI at 5 bp | Sharpe, 10 bp | daily turnover |
|---|---|---|---|---|---|
| hist_mean | 0.73 | 0.69 | [0.16, 1.16] | 0.64 | 0.04 |
| ar5 | 0.86 | -0.03 | [-0.57, 0.40] | -0.92 | 0.80 |
| ridge | 0.71 | -0.30 | [-0.81, 0.18] | -1.30 | 0.86 |
| lgbm | 1.04 | -0.05 | [-0.55, 0.43] | -1.14 | 0.90 |
| lstm | 1.20 | 0.31 | [-0.29, 0.83] | -0.58 | 0.71 |
| transformer | 1.19 | 0.19 | [-0.42, 0.69] | -0.80 | 0.82 |
| ensemble | 1.25 | 0.26 | [-0.34, 0.77] | -0.73 | 0.81 |

The models rebalance about 80% of the book every day. At 5 bp a side that costs
roughly 10% a year, which is about as much as the gross return. Large-cap US
stocks really do trade at a few basis points, so 5 bp is not a harsh
assumption, and none of the net Sharpe ratios for the daily models are
distinguishable from zero.

The chart at the top is also worth a second look. After costs, the LSTM,
Transformer and ensemble were roughly flat from 2014 to early 2024, and most of
their net gain came in the last two and a half years. A decade of nothing
followed by a good stretch is not what a reliable signal looks like.

`hist_mean` looks like the winner after costs. It isn't a forecasting model in
any real sense: it goes long the stocks with the best past risk-adjusted
return and almost never trades. In most years that means long META and AAPL and
short QCOM, SAP and LRCX, and it works because the universe is made of stocks
that are large today. It is here as a warning about survivorship bias, not as a strategy.

### Making the signal cheaper to trade

![Turnover sensitivity](results/figures/turnover_sensitivity.png)

The daily forecasts jump around a lot, so I tried averaging each stock's
forecast over the previous few days (an exponential moving average with
half-lives of 2 to 20 days) before ranking
([table](results/tables/turnover_sensitivity_5bp.csv)). This cuts turnover from
about 0.8 to 0.2 at a half-life of 5 days, and at 5 bp the ensemble's Sharpe goes
from 0.26 to 0.53 (CI 0.04 to 1.04). The LSTM at a half-life of 2 reaches 0.74.

I wouldn't read too much into this. The IC falls as the smoothing increases, so
the net gain comes from trading less and not from a better forecast. Heavily
smoothed forecasts also start to behave like `hist_mean`, a slow bet on the
stocks that have done well, which gets 0.69 in this universe for the reasons
above. Five half-lives were tested and the best one is a selected number, so
it should not be quoted on its own.

### Other things that came out of this

![Seed spread](results/figures/neural_seed_spread.png)

#### Random seeds matter as much as architecture

The three LSTM seeds have ICs
of 1.6%, 1.6% and 2.5%, and the three Transformer seeds 1.1% to 1.8%
([table](results/tables/neural_seed_ic.csv)). Averaging them gives 2.6% and
2.1%, better than any single seed. A comparison between two architectures run
with one seed each would mostly be measuring seed noise.

#### LightGBM spends its splits on the market

About 47% of the
gain comes from three market-wide features (21-day market momentum, the
day's market return and market volatility). Those are identical for every
stock on a given day, so they help predict the level of returns but can't help
rank stocks. This is probably why LightGBM has the best R² of the single models
and one of the weakest ICs.

![LightGBM importance](results/figures/lgbm_importance.png)

#### The Transformer was not worth the compute

It took about an hour on a
2-core CPU, against 6 minutes for the LSTM and seconds for LightGBM and ridge,
and came out below the LSTM on IC and in every backtest.

## Limitations

- The 18 stocks were picked in 2026. Equal-weight buy-and-hold
  of them returned 25% a year over the test period (Sharpe 1.05), which nobody
  could have known to buy in 2014. This is survivorship bias; the long-short
  design reduces it but doesn't remove it.
- With 18 stocks the top and bottom thirds are 6
  names each, so the portfolio is concentrated and IC estimates are noisy. A
  real cross-sectional study would use hundreds of stocks.
- Almost everything here is tech, so the "cross-section" is
  narrower than 18 names suggests.
- The backtest assumes you can trade at the close
  you used to compute the signal. In practice you'd trade the next open or use a
  closing auction, and some of the short-horizon effect would be lost.
- Returns ignore dividends, and the short side pays no borrowing cost.

## Running it

```bash
pip install -r requirements.txt
python scripts/download_data.py      # a few minutes, writes data/raw/*.csv
python scripts/run_experiment.py     # all models; ~1 hour on CPU, mostly the Transformer
python scripts/evaluate.py           # tables and figures in results/
python -m pytest                     # 21 tests, synthetic data, no download needed
```

`run_experiment.py --models ridge lgbm` runs a subset, and each fold is cached
so an interrupted run picks up where it stopped. The universe, years and model
settings are in `configs/default.yaml`.

The tests check the things that are easy to get wrong silently: that changing
future prices doesn't change any past feature, that no training target falls
inside the test year, that the Diebold-Mariano test and Newey-West errors
behave on synthetic data, and that backtest costs equal turnover times the cost
rate.

## Layout

```
configs/default.yaml       universe, test years, model settings
src/stockpred/
    data.py                download and cleaning
    features.py            features and target (no lookahead, tested)
    splits.py              walk-forward folds with purging
    models/                baselines, ridge, LightGBM, LSTM, Transformer
    metrics.py             R² vs zero, IC, Newey-West, Diebold-Mariano
    backtest.py            long-short portfolio, costs, bootstrap Sharpe
scripts/                   download_data, run_experiment, evaluate
tests/                     pytest suite
results/tables, figures    everything quoted in this README
docs/notes.md              design decisions and open questions
```

## References

- Gu, S., Kelly, B. and Xiu, D. (2020). Empirical asset pricing via machine
  learning. *Review of Financial Studies* 33(5), 2223-2273.
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out
  of sample: can anything beat the historical average? *Review of Financial
  Studies* 21(4), 1509-1531.
- Fischer, T. and Krauss, C. (2018). Deep learning with long short-term memory
  networks for financial market predictions. *European Journal of Operational
  Research* 270(2), 654-669.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy.
  *Journal of Business & Economic Statistics* 13(3), 253-263.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite,
  heteroskedasticity and autocorrelation consistent covariance matrix.
  *Econometrica* 55(3), 703-708.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
  (Chapter 7 on purged cross-validation.)

This is a research project, not investment advice.
