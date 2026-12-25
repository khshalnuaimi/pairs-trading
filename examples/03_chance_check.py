"""Chance check: how many random-walk pairs pass the cointegration threshold.

Simulates 31 independent random walks of 252 days (1.5% daily volatility), where
no pair is truly cointegrated, runs the Engle-Granger selector on them at the
0.05 level, and prints the number of selected pairs for each seed. It needs no
price data.

Run with::

    uv run python examples/03_chance_check.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pairs_trading.cointegration import engle_granger_pairs

N_TICKERS = 31
FORMATION = 252
DAILY_VOL = 0.015
PVALUE = 0.05
SEEDS = (1, 2, 3, 4, 5, 6)


def main() -> None:
    n_pairs = N_TICKERS * (N_TICKERS - 1) // 2
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        steps = rng.normal(0, DAILY_VOL, (FORMATION, N_TICKERS))
        prices = pd.DataFrame(
            100 * np.exp(np.cumsum(steps, axis=0)),
            columns=[f"S{i}" for i in range(N_TICKERS)],
        )
        pairs = engle_granger_pairs(prices, PVALUE, FORMATION)
        print(f"seed {seed}: {len(pairs)} of {n_pairs} pairs selected")


if __name__ == "__main__":
    main()
