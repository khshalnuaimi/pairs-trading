"""Performance metrics for return series.

All functions operate on a series (or array) of *periodic* simple returns,
typically daily. Annualization uses a configurable number of periods per year
(``periods_per_year``), defaulting to 252 trading days.

NaN policy
----------
Every function here applies one explicit, shared policy: a non-finite return
(``NaN`` or ``inf``) is treated as **zero** — a flat, no-position period — and
the observation is *kept* on the time axis rather than dropped. This is what the
backtest produces (it fills missing leg returns with 0), and keeping the
observation means the equity curve, drawdown, volatility, and annualization all
count the same number of periods. The single helper :func:`_clean` implements
the policy and every metric routes through it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "annualized_return",
    "annualized_volatility",
    "cumulative_return",
    "equity_curve",
    "max_drawdown",
    "sharpe_ratio",
    "summarize",
]

TRADING_DAYS_PER_YEAR = 252


def _clean(returns: pd.Series | np.ndarray) -> np.ndarray:
    """Return a 1-D float array with non-finite returns replaced by 0.0.

    Implements the module's shared NaN policy: a ``NaN`` or ``inf`` return is a
    flat (zero-return) period and is kept, not dropped, so every metric counts
    the same number of periods.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.

    Returns
    -------
    numpy.ndarray
        Returns as a 1-D float array with non-finite values set to 0.0.
    """
    arr = np.asarray(returns, dtype=float).ravel()
    return np.where(np.isfinite(arr), arr, 0.0)


def cumulative_return(returns: pd.Series | np.ndarray) -> float:
    """Total compounded return over the whole series.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.

    Returns
    -------
    float
        ``prod(1 + r) - 1``. Returns ``0.0`` for an empty series.
    """
    arr = _clean(returns)
    if arr.size == 0:
        return 0.0
    return float(np.prod(1.0 + arr) - 1.0)


def equity_curve(returns: pd.Series | np.ndarray, initial: float = 1.0) -> pd.Series:
    """Compounded equity curve from periodic returns.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.
    initial : float, default 1.0
        Starting equity value.

    Returns
    -------
    pandas.Series
        ``initial * cumprod(1 + r)`` under the shared NaN policy (non-finite
        returns count as 0). Preserves the index when ``returns`` is a Series;
        otherwise uses a default integer index.
    """
    arr = _clean(returns)
    curve = initial * np.cumprod(1.0 + arr)
    if isinstance(returns, pd.Series):
        return pd.Series(curve, index=returns.index)
    return pd.Series(curve)


def annualized_return(
    returns: pd.Series | np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Geometric annualized return (CAGR) of a periodic return series.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.
    periods_per_year : int, default 252
        Number of return periods in one year.

    Returns
    -------
    float
        ``(1 + total) ** (periods_per_year / n) - 1``. Returns ``0.0`` for an
        empty series.
    """
    arr = _clean(returns)
    n = arr.size
    if n == 0:
        return 0.0
    total_growth = float(np.prod(1.0 + arr))
    if total_growth <= 0.0:
        # Total wipe-out (or worse); CAGR is not well defined, report -100%.
        return -1.0
    return float(total_growth ** (periods_per_year / n) - 1.0)


def annualized_volatility(
    returns: pd.Series | np.ndarray,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized volatility (standard deviation) of periodic returns.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.
    periods_per_year : int, default 252
        Number of return periods in one year.

    Returns
    -------
    float
        Sample standard deviation scaled by ``sqrt(periods_per_year)``. Returns
        ``0.0`` if fewer than two observations are available.
    """
    arr = _clean(returns)
    if arr.size < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Annualized Sharpe ratio of a periodic return series.

    The risk-free rate is interpreted as an *annual* rate and converted to a
    per-period rate before computing excess returns.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.
    risk_free_rate : float, default 0.0
        Annual risk-free rate (e.g. ``0.02`` for 2%).
    periods_per_year : int, default 252
        Number of return periods in one year.

    Returns
    -------
    float
        Annualized Sharpe ratio. Returns ``0.0`` when volatility is zero or
        fewer than two observations are available.
    """
    arr = _clean(returns)
    if arr.size < 2:
        return 0.0
    per_period_rf = risk_free_rate / periods_per_year
    excess = arr - per_period_rf
    std = np.std(excess, ddof=1)
    if std == 0.0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Maximum peak-to-trough drawdown of the compounded equity curve.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.

    Returns
    -------
    float
        Most negative drawdown as a non-positive fraction (e.g. ``-0.20`` for a
        20% drawdown). Returns ``0.0`` for an empty series.

    Notes
    -----
    The equity curve is seeded with the **initial value 1.0** before the first
    return. Without that seed an opening loss has no prior peak to draw down
    from and would read as a 0% drawdown: e.g. returns ``[-0.10, 0.0]`` is a
    real 10% drawdown, not 0.
    """
    arr = _clean(returns)
    if arr.size == 0:
        return 0.0
    # Seed with the starting equity (1.0) so a drop on the very first period is
    # measured against the true peak, not against the post-loss level.
    curve = np.concatenate(([1.0], np.cumprod(1.0 + arr)))
    running_max = np.maximum.accumulate(curve)
    drawdowns = curve / running_max - 1.0
    return float(drawdowns.min())


def summarize(
    returns: pd.Series | np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Bundle the headline performance metrics into a dictionary.

    Parameters
    ----------
    returns : pandas.Series or numpy.ndarray
        Periodic simple returns.
    risk_free_rate : float, default 0.0
        Annual risk-free rate used for the Sharpe ratio.
    periods_per_year : int, default 252
        Number of return periods in one year.

    Returns
    -------
    dict of str to float
        Keys: ``cumulative_return``, ``annualized_return``,
        ``annualized_volatility``, ``sharpe_ratio``, ``max_drawdown``.
    """
    return {
        "cumulative_return": cumulative_return(returns),
        "annualized_return": annualized_return(returns, periods_per_year),
        "annualized_volatility": annualized_volatility(returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(returns),
    }
