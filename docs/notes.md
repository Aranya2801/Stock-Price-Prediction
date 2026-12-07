# Design notes

Things I decided along the way, and why. Mostly for future me.

## Why predict returns and not prices

Most stock prediction tutorials train an LSTM on min-max scaled closing prices
and report an R² near 0.99. That
number is almost entirely the persistence of the price level. Predicting
"tomorrow's close = today's close" already gets R² = 0.998 on these stocks
(`results/tables/price_level_trap.csv`), and that forecast contains no
information at all. The scaler was also fit on the full series, test period
included, which leaks the future range of the price into training.

So the target here is the next-day log return, and the benchmark is a forecast
of zero.

## Target scaling

Models are trained on `return / vol_63` rather than on the raw return. Without
this, a few days in March 2020 and a few NFLX/META earnings gaps dominate the
squared-error loss. The scaled target is also clipped at ±5. Forecasts are
multiplied back by `vol_63` before any metric is computed.

## Purging

The target for day t is the return over t → t+1. A training row dated on the
last trading day before the test year has its target inside the test year, so
it is dropped. Same thing between the fit and validation parts of each training
window. With a one-day horizon this only removes one day per boundary, but the
code is written so a longer horizon would purge correctly too.

## Validation and early stopping

The last 252 trading days of each training window are the validation set. It
is used for:

- ridge: picking alpha, then the model is refit on fit + validation
- LightGBM: picking the number of trees, then refit on fit + validation with
  10% more rounds
- LSTM / Transformer: early stopping. These are **not** refit, so they see one
  year less data than ridge and LightGBM in every fold. Refitting a neural net
  for a fixed number of epochs felt less reliable than just living with that.

Nothing was tuned on the test years. The LightGBM parameters and network sizes
were set once from what is reasonable for ~50k noisy rows, and I did not go back
and change them after seeing results. The forecast-smoothing half-life in the
README is reported as a sensitivity table over five values for that reason,
not as a single "best" number.

## Seeds

The neural models are trained with three seeds per fold and the forecasts are
averaged. Single seeds disagree a lot (see `neural_seed_spread.png`), which is
itself a result worth knowing: one LSTM run on daily returns tells you very
little.

## Why a long-short backtest

The universe is 18 large tech names that exist today. Anything long-only on
this list looks brilliant in hindsight because the list was chosen after the
fact. Equal-weight buy-and-hold of these 18 stocks returned about 25% a year
over the test period, which says more about the selection than about any
model. A dollar-neutral portfolio ranked by forecast removes most of that
effect, though not all of it (the stocks that were going to win are still the
ones in the sample).

## Data quirks

- Prices are split-adjusted but not dividend-adjusted. For these stocks the
  dividend yield is small, and missing a dividend only shifts that day's return
  by a few basis points.
- DELL is the post-2016 listing and UBER starts in 2019, so the panel is
  unbalanced. The cross-sectional features and the backtest handle a changing
  number of names per day.
- `download_data.py` prints any daily move larger than ±60% so unadjusted splits
  can be checked by hand. The only one in this data is AAPL on 2000-09-29,
  which is real, and before the sample starts anyway.

## Things I tried or want to try

- Feature importance in LightGBM is dominated by market-wide features
  (`mkt_mom_21`, `mkt_ret`, `mkt_vol_21`). Those are the same for every stock on
  a given day, so they cannot help a cross-sectional ranking. A version trained
  on cross-sectionally demeaned targets would probably rank better.
- Longer horizons (5 and 21 days). The purge logic already supports it.
- A broader universe with delisted stocks. That needs CRSP or similar; the free
  sources only have survivors.
- Weekly rebalancing as an alternative to smoothing.
