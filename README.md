# pairs-trading

An implementation of classic statistical pairs-trading methods: distance-based selection (sum of squared deviations) and Engle-Granger cointegration, with a z-score trading rule and a formation/trading backtest engine, built from scratch on free public S&P 500 data.

[![Tests](https://github.com/khshalnuaimi/pairs-trading/actions/workflows/tests.yml/badge.svg)](https://github.com/khshalnuaimi/pairs-trading/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Build from source](https://img.shields.io/badge/build-from%20source-informational)

## Overview

Pairs trading is a market-neutral strategy that bets on the *relative* price of two related securities rather than the direction of the market. Pick two assets whose prices have historically moved together, build a spread between them, and trade the spread when it stretches unusually far from its historical level — short the rich leg, long the cheap leg — on the premise that the spread mean-reverts. Because the two legs are held in offsetting long and short positions, broad market moves largely cancel out and the profit comes from the spread closing, not from either stock rising.

The hard part is choosing *which* pairs to trade. Two families of methods dominate the literature. The **distance** approach (Gatev, Goetzmann & Rouwenhorst 2006; revisited by Do & Faff 2010) is model-free: normalise each price series to a common start, then pick the pairs whose normalised prices have tracked each other most tightly, scored by the sum of squared deviations. The **cointegration** approach (Engle & Granger 1987) is explicitly statistical: it looks for pairs whose prices share a common stochastic trend so that a specific linear combination of them is stationary, which gives both a principled hedge ratio and a formal stationarity test for the spread.

This library implements both selection families, a z-score signal generator using the classic 2-sigma entry/exit rule, and a backtest engine that respects the standard formation/trading split: pairs are chosen and calibrated on an in-sample formation window, then traded out of sample. It runs on free daily price data pulled from Yahoo Finance, so the whole study is reproducible without any paid data feed.

## Methods

### Distance (sum of squared deviations)

Normalise each price series so it starts at 1.0, then score every pair by the sum of squared deviations between the two normalised series over the formation window:

```
SSD(i, j) = sum_t ( P_i_norm(t) - P_j_norm(t) )^2
```

Lower SSD means the two normalised series tracked each other more closely. The pairs with the smallest SSD are selected. The traded spread is the difference of the normalised prices.

### Engle-Granger cointegration

Two non-stationary price series are cointegrated if some linear combination of them is stationary. The Engle-Granger two-step test:

1. Estimate the hedge ratio `beta` by OLS: `P1 = alpha + beta * P2 + residual`.
2. Test the residual for a unit root with the augmented Dickey-Fuller (ADF) test.

```
spread = P1 - (alpha + beta * P2)
```

If the test rejects the unit-root null (p-value below a chosen threshold), the pair is selected and its residual spread is treated as stationary. Both orderings of each pair are tested because OLS is not symmetric, and the ordering with the stronger stationarity evidence is kept.

One subtlety matters for correctness. A plain ADF test on the OLS residuals uses the *wrong* critical values: the residuals come from a regression that itself estimated the cointegrating vector, which shifts the null distribution. The selection decision therefore uses `statsmodels.tsa.stattools.coint`, the augmented Engle-Granger test with the correct MacKinnon p-values, while the reported hedge ratio and intercept still come from the explicit `OLS` fit so the traded spread matches the quantity tested. (Using the proper EG critical values is stricter than a naive residual-ADF screen, so it selects fewer pairs. It does not correct for testing many pairs at once; see the caveat under [The study](#the-study-examples02_studypy).)

### Trading signal: the 2-sigma rule

Standardise the spread into a z-score using the formation-window mean and standard deviation (kept fixed out of sample to avoid look-ahead bias):

```
z(t) = ( spread(t) - mean_formation ) / std_formation
```

A simple state machine trades the spread:

- Enter **short the spread** when `z > +2` (short leg 1, long leg 2).
- Enter **long the spread** when `z < -2` (long leg 1, short leg 2).
- **Exit to flat** when the spread reverts back through zero (or a configurable exit band).

Positions take values in `{-1, 0, +1}`. The position holds **1 share of leg 1 and `beta` shares of leg 2** — exactly the hedge that defines the traded spread (`beta = 1` for distance). Its realised P&L is the dollar P&L those shares actually earn, normalised by the gross dollar exposure committed at the start of the period, so each pair carries **one unit of gross capital**. With lagged price levels `P1`, `P2` and simple returns `r1`, `r2`, a `+1` (long-spread) position earns

```
return = ( P1 * r1 - beta * P2 * r2 ) / ( P1 + |beta| * P2 )
```

per period — equivalently `v1 * r1 - v2 * r2` with the **price-level-dependent** dollar weights `v1 = P1 / (P1 + |beta| P2)` (long leg 1) and `v2 = beta * P2 / (P1 + |beta| P2)` (short leg 2). The P&L legs are computed on the same price series the traded spread is defined on, so the position's P&L and its signal never disagree about what is held:

- **Distance** (hedge ratio = 1): trades a **near-dollar-neutral** book normalised to **unit gross exposure** — gross capital is held at 1 unit by the `P1 + |beta| P2` denominator, while the long and short legs carry *equal* dollars only when the two normalised leg prices coincide. Because both legs start at 1.0 by construction and distance selects pairs that track closely, the normalised prices stay near parity around the formation base, so the book is *approximately* dollar-neutral near formation; as the normalised legs drift apart out of sample the dollar weights `P1n / (P1n + P2n)` and `P2n / (P1n + P2n)` diverge from 50/50 and exact dollar-neutrality no longer holds. Unit gross exposure is guaranteed throughout; exact dollar-neutrality is not.
- **Cointegration** (fitted `beta`): trades the **cointegrating hedge** — 1 share of leg 1 against `beta` shares of leg 2 — the combination whose residual spread passed the stationarity screen. This is **hedge-ratio / spread-neutral, not dollar-neutral** for `beta != 1` (the dollar value of the short leg is `beta * P2`, which equals `P1` only by coincidence). The P&L is normalised by gross exposure to **1 unit** of capital, and therefore genuinely depends on both the fitted hedge ratio and the price levels.

Signals are lagged one day in the backtest. A level observed at today's close sets the position that earns the move from today's close to tomorrow's. This assumes the trade fills at today's close. For the distance method, both the formation and trading spreads — and the P&L legs — are normalised to the **same** (formation-start) base price, so the fixed formation z-score moments stay coherent out of sample and the P&L legs match the traded spread exactly.

## Install

```bash
git clone https://github.com/khshalnuaimi/pairs-trading.git
cd pairs-trading
uv sync --extra examples
```

The core library (selection, signals, backtest, metrics) depends only on numpy, pandas, and statsmodels (which pulls in scipy transitively). The `examples` extra adds matplotlib, yfinance, and pyarrow for fetching data and drawing figures.

## Quickstart

```python
from pairs_trading.data import load_prices
from pairs_trading.distance import select_pairs_distance
from pairs_trading.backtest import run_backtest

prices = load_prices(("KO", "PEP", "V", "MA", "XOM", "CVX"),
                     start="2018-01-01", end="2020-12-31").prices

# 12 months formation, then trade out of sample.
pairs = select_pairs_distance(prices, n_top=3, formation=252)
result = run_backtest(prices, pairs, formation=252, trading=126)

print(result.metrics)          # cumulative/annualized return, vol, Sharpe, max drawdown
for p in result.pairs:
    print(p.asset1, p.asset2, p.metrics["sharpe_ratio"])
```

Swap `select_pairs_distance` for `engle_granger_pairs(prices, pvalue_threshold=0.05, formation=252)` to trade cointegration-selected pairs instead.

<a id="how-look-ahead-is-avoided"></a>

### What the backtest knows at each step

The default workflow uses past prices to select pairs and set positions. **Returns during a gap can depend on later price availability.** The backtest records zero returns after the last day in the window when both stocks have a price. It can therefore miss a delisting loss.

- **`load_prices` leaves missing prices missing.** It fills no gaps and drops no tickers, so the panel may be ragged. A late starter keeps its leading NaNs, a delisted name its trailing NaNs. Whether a price is missing on a given date never depends on later dates. The selectors and backtest accept this panel directly.
- **Selection scores on the formation slice only.** Both `select_pairs_distance` and `engle_granger_pairs` use only `prices.iloc[:formation]`. Both also skip tickers with prices on fewer than 95% of formation days (`min_coverage`), using the same rule and default as `run_backtest`. Tickers on different trading calendars lose coverage on each other's holidays. Align the calendars, or pass the same lower `min_coverage` to the selector and `run_backtest`.
- **`run_backtest` picks its tradeable universe from the formation window alone** (a ticker is eligible iff it has enough *formation-window* coverage). A name absent during formation is excluded. On a trading day when a leg has no price, the position is kept. If both prices become available together again, the backtest carries the missing price forward for valuation until it returns. It records the other leg’s moves daily during the gap. Once the last joint price has passed, the zero-return rule also excludes any subsequent move in the other leg.

`load_prices(..., coverage_filter=True)` is available as an **exploration-only** convenience that returns a dense rectangular panel (dropping names below `min_coverage` over the *whole* requested window and trimming to a common window). That coverage is measured over formation **and** trading, so it uses future availability to choose the universe — **do not** pass its output into `run_backtest`. Use the default (`coverage_filter=False`) for backtests.

## The study

`examples/02_study.py` runs a head-to-head comparison of the two selection families on a fixed, sector-diversified sample of liquid S&P 500 names. It walks several non-overlapping 12-month formation / 6-month trading windows, selects pairs by distance and by cointegration on each formation window, trades both out of sample, and reports per-window and concatenated performance. `examples/01_quickstart.py` is a smaller single-window walkthrough that prints metrics and saves the spread/z-score and equity-curve figures below. `examples/03_chance_check.py` runs the cointegration selector on simulated random walks and needs no price data. All market data comes from Yahoo Finance via `yfinance` and is cached locally under `data/`. If Yahoo returns no prices for some tickers, `load_prices` names them in a warning and does not cache the download. The example then runs without those tickers, and its numbers may differ from the ones below. Run it again to retry.

## Results

The figures and numbers below come from running the examples on real Yahoo
Finance data — no values are hand-edited. The scripts use fixed dates, so a rerun
should differ only if Yahoo has revised its past prices or library versions
differ. Both studies were rerun on 26 December 2026 after `load_prices` stopped
filling gaps. The downloaded prices had no gaps, and the distance pairs, their
SSD values and every value in the tables below came out the same.

### Quickstart (`examples/01_quickstart.py`)

A single window on 30 liquid S&P 500 names (755 daily rows, 2018-01-02 to
2020-12-30). The top-5 distance pairs by formation-window SSD were
`CL/T` (SSD 0.2105), `CVX/XOM` (0.2953), `MSFT/V` (0.3003), `KO/VZ` (0.3355),
and `JNJ/PEP` (0.4198). Traded equal-weighted, one unit of gross exposure per
pair (a near-dollar-neutral book — exactly dollar-neutral only when the
normalised legs are at parity), over the 126-day out-of-sample window, the
portfolio returned:

| metric                | value   |
| --------------------- | ------- |
| cumulative return     |  2.42%  |
| annualized return     |  4.90%  |
| annualized volatility |  2.43%  |
| Sharpe ratio          |  1.98   |
| max drawdown          | -0.80%  |

The panel below shows the spread and z-score for the top pair, `CL/T`. The
z-score ranges from about −1.6 to +3.7. The spread first crosses +2σ in February
and returns to its formation mean in April. It widens again in late April and
remains above the mean at the end of the window. Tightness in the formation
window therefore did not guarantee clean mean reversion out of sample. The
headline single-window Sharpe of 1.98 is flattering precisely because it is one
short, favourable window — the multi-window study below gives the more realistic
picture.

![Spread and z-score for the top distance pair (CL/T), trading window](docs/assets/spread_zscore.png)

![Distance pairs portfolio out-of-sample equity curve](docs/assets/equity_curve.png)

### The study (`examples/02_study.py`)

Distance vs cointegration over three non-overlapping 12-month formation /
6-month trading windows on a fixed sector-diversified sample (31 names, 1510
rows, 2017-01-03 to 2022-12-30). The windows use the first 1134 rows. The
remaining 376 rows are too few for a fourth window (378 rows) and are not used.
Distance always takes its 10 tightest pairs;
cointegration selects every pair below the 0.05 Engle-Granger threshold (42, 28,
and 63 pairs across the three windows — the proper EG critical values are
stricter than a naive residual-ADF screen, so fewer pairs qualify).

**These pair counts are within the range that chance alone produces.** Each
window tests all 465 pairs at the 0.05 level, in both orderings, with no
multiple-testing correction. As a check, the same selector was run on 31
independent simulated random walks (252 days, 1.5% daily volatility), where no
pair is truly cointegrated. Six runs selected 67, 36, 25, 50, 19 and 110 pairs
(`examples/03_chance_check.py`, seeds 1 to 6). Passing the threshold is
therefore a screening rule here, not evidence that a pair is cointegrated.

Per-window out-of-sample Sharpe:

| window | distance pairs | distance Sharpe | distance cum. | coint. pairs | coint. Sharpe | coint. cum. |
| ------ | -------------- | --------------- | ------------- | ------------ | ------------- | ----------- |
| 1      | 10             | -0.77           | -1.0%         |  42          |  1.63         |  8.5%       |
| 2      | 10             | -0.45           | -0.6%         |  28          |  0.40         |  0.6%       |
| 3      | 10             |  0.68           |  0.7%         |  63          |  0.73         |  1.4%       |

Concatenating the trading windows into one out-of-sample track record (378
trading days each):

| metric                | distance | cointegration |
| --------------------- | -------- | ------------- |
| cumulative return     | -0.86%   | 10.63%        |
| annualized return     | -0.57%   |  6.97%        |
| annualized volatility |  2.36%   |  6.62%        |
| Sharpe ratio          | -0.23    |  1.05         |
| max drawdown          | -3.38%   | -4.28%        |

On this small universe and sample period the cointegration book is the stronger
of the two: it wins all three windows and earns a positive concatenated Sharpe
(1.05) against distance's negative result (−0.23). As read from the figure
below, about 7 percentage points of its return come from a jump over one or two
trading days early in window 1. The result therefore rests largely on one
episode, whose cause was not examined here. The book also has meaningfully
higher volatility (6.6% vs 2.4% annualised). Both books carry one unit of gross
exposure per pair. The cointegration book is not dollar-neutral, so it can carry
net market exposure. The cause of the higher volatility was not measured here.
None of this survives contact with reality: it is a frictionless toy study (no
transaction costs, financing, or slippage, equal weighting, a tiny fixed
universe, and a single historical period). The tickers were chosen by hand, not
taken from index membership at each formation date, so the results may carry
survivorship bias. For these reasons, the gap is illustrative rather
than evidence that one family beats the other in general. That is exactly why the
flattering single-window quickstart Sharpe should not be taken at face value.

![Distance vs cointegration concatenated out-of-sample equity](docs/assets/study_equity_comparison.png)

![Out-of-sample Sharpe by window, distance vs cointegration](docs/assets/study_sharpe_by_window.png)

Run them yourself (the first two download prices for fixed dates; the third uses
fixed seeds):

```bash
uv run python examples/01_quickstart.py
uv run python examples/02_study.py
uv run python examples/03_chance_check.py
```

## References

- Do, B., & Faff, R. (2010). Does Simple Pairs Trading Still Work? *Financial Analysts Journal*, 66(4), 83-95. https://doi.org/10.2469/faj.v66.n4.1
- Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs Trading: Performance of a Relative-Value Arbitrage Rule. *The Review of Financial Studies*, 19(3), 797-827. https://doi.org/10.1093/rfs/hhj020
- Engle, R. F., & Granger, C. W. J. (1987). Co-Integration and Error Correction: Representation, Estimation, and Testing. *Econometrica*, 55(2), 251-276. https://doi.org/10.2307/1913236

## Citation

If you use this code, please cite it via the metadata in [`CITATION.cff`](CITATION.cff).

## License

Released under the MIT License. See [`LICENSE`](LICENSE). Prices come from Yahoo Finance through yfinance and are not included in this repository. The MIT License covers only the code. Use of the data is subject to Yahoo's terms. yfinance is not affiliated with Yahoo.

---

This project uses free public market data and is provided for research and education only. It is not investment advice, and nothing here is a recommendation to trade any security. Past performance of any backtest does not indicate future results.
