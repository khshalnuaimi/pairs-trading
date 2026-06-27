"""Classic statistical pairs-trading methods.

An implementation of two canonical pair-selection families and a backtest
engine:

* **Distance / SSD** (Gatev et al. 2006; Do & Faff 2010) —
  :func:`~pairs_trading.distance.select_pairs_distance`.
* **Engle-Granger cointegration** (Engle & Granger 1987) —
  :func:`~pairs_trading.cointegration.engle_granger_pairs`.

Trading uses the z-score (2-sigma) state machine in
:mod:`pairs_trading.signals`, evaluated out of sample by
:func:`~pairs_trading.backtest.run_backtest`. Performance metrics live in
:mod:`pairs_trading.metrics`.

This software is for research and education only and is not investment advice.
"""

from __future__ import annotations

from .backtest import BacktestResult, PairBacktest, run_backtest
from .cointegration import CointResult, engle_granger_pair, engle_granger_pairs
from .distance import PairScore, normalize_prices, select_pairs_distance, ssd_matrix
from .metrics import (
    annualized_return,
    annualized_volatility,
    cumulative_return,
    max_drawdown,
    sharpe_ratio,
)
from .signals import (
    build_positions,
    distance_spread,
    generate_signals,
    residual_spread,
    zscore,
)

__version__ = "0.1.0"

__all__ = [
    # selection
    "select_pairs_distance",
    "ssd_matrix",
    "normalize_prices",
    "PairScore",
    "engle_granger_pairs",
    "engle_granger_pair",
    "CointResult",
    # signals
    "distance_spread",
    "residual_spread",
    "zscore",
    "generate_signals",
    "build_positions",
    # backtest
    "run_backtest",
    "BacktestResult",
    "PairBacktest",
    # metrics
    "sharpe_ratio",
    "annualized_return",
    "annualized_volatility",
    "max_drawdown",
    "cumulative_return",
    "__version__",
]
