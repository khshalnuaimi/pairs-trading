"""Trading-signal construction: spread, z-score, and the 2-sigma state machine.

The spread of a pair is the quantity expected to mean-revert. For the distance
method it is the difference of normalised prices; for the cointegration method
it is the OLS residual ``P1 - (alpha + beta * P2)``.

The spread is standardised into a z-score. A position state machine then trades
the 2-sigma rule of Gatev et al. (2006): open a position when the z-score
crosses an entry band, and close it when the spread reverts back through zero
(its long-run mean). Positions are expressed as ``+1`` (long the spread, i.e.
long leg 1 / short leg 2), ``-1`` (short the spread), or ``0`` (flat).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "build_positions",
    "distance_spread",
    "generate_signals",
    "residual_spread",
    "zscore",
]


def distance_spread(
    p1: pd.Series,
    p2: pd.Series,
    base: tuple[float, float] | None = None,
) -> pd.Series:
    """Spread for the distance method: difference of normalised prices.

    Each leg is rebased by dividing by a base price before differencing, so the
    spread is unit-free and centred near zero when the two series track each
    other.

    The base is the crux of the convention. In a formation/trading backtest the
    trading spread must be expressed in the **same coordinates** the formation
    moments were estimated in (Gatev et al. 2006): both windows are normalised
    to the *formation-start* price, so a z-score
    ``(spread - formation_mean) / formation_std`` is coherent across the split.
    Pass ``base`` to pin both windows to that shared base; omit it and each leg
    is rebased to its own first valid observation (the right behaviour for a
    stand-alone formation-window computation).

    Parameters
    ----------
    p1, p2 : pandas.Series
        Price series for the two legs.
    base : tuple of (float, float) or None, default None
        ``(base1, base2)`` divisors for ``p1`` and ``p2`` respectively. When
        ``None``, each leg is divided by its own first valid observation. Supply
        the formation-window base prices when standardising a trading window so
        formation and trading spreads share one coordinate system.

    Returns
    -------
    pandas.Series
        ``p1 / base1 - p2 / base2`` aligned on the common index.
    """
    joined = pd.concat([p1, p2], axis=1, join="inner")
    leg1 = joined.iloc[:, 0]
    leg2 = joined.iloc[:, 1]
    if base is None:
        base1 = leg1.loc[leg1.first_valid_index()]
        base2 = leg2.loc[leg2.first_valid_index()]
    else:
        base1, base2 = base
    spread: pd.Series = leg1 / base1 - leg2 / base2
    spread.name = "spread"
    return spread


def residual_spread(
    p1: pd.Series,
    p2: pd.Series,
    hedge_ratio: float,
    intercept: float = 0.0,
) -> pd.Series:
    r"""Spread for the cointegration method: ``p1 - (intercept + beta * p2)``.

    Parameters
    ----------
    p1, p2 : pandas.Series
        Price series for the dependent and independent legs respectively.
    hedge_ratio : float
        OLS slope :math:`\\beta` estimated on the formation window.
    intercept : float, default 0.0
        OLS intercept :math:`\\alpha`.

    Returns
    -------
    pandas.Series
        The residual spread aligned on the common index.
    """
    joined = pd.concat([p1, p2], axis=1, join="inner")
    leg1 = joined.iloc[:, 0]
    leg2 = joined.iloc[:, 1]
    return (leg1 - (intercept + hedge_ratio * leg2)).rename("spread")


def zscore(
    spread: pd.Series,
    mean: float | None = None,
    std: float | None = None,
) -> pd.Series:
    """Standardise a spread into a z-score.

    If ``mean`` and ``std`` are not supplied they are estimated from the spread
    itself. To avoid look-ahead bias in a backtest, pass the formation-window
    moments explicitly when standardising the trading window.

    Parameters
    ----------
    spread : pandas.Series
        The spread series.
    mean : float or None, default None
        Mean to subtract. ``None`` uses ``spread.mean()``.
    std : float or None, default None
        Standard deviation to divide by. ``None`` uses ``spread.std(ddof=1)``.

    Returns
    -------
    pandas.Series
        ``(spread - mean) / std``.

    Raises
    ------
    ValueError
        If the standard deviation to divide by is zero or non-finite.
    """
    mu = spread.mean() if mean is None else mean
    sigma = spread.std(ddof=1) if std is None else std
    if not np.isfinite(sigma) or sigma == 0.0:
        raise ValueError("Spread standard deviation is zero or non-finite; cannot z-score.")
    return ((spread - mu) / sigma).rename("zscore")


def generate_signals(
    z: pd.Series,
    entry: float = 2.0,
    exit: float = 0.0,
) -> pd.Series:
    """Map a z-score series to position states with the 2-sigma rule.

    The state machine carries the current position forward until an exit
    condition is met:

    * From flat (``0``): go short the spread (``-1``) when ``z > entry``; go long
      the spread (``+1``) when ``z < -entry``.
    * From short (``-1``): close to flat when ``z <= exit`` (the spread has
      reverted down through the exit band).
    * From long (``+1``): close to flat when ``z >= -exit`` (reverted up through
      the exit band).

    With the default ``exit=0`` a position is held until the z-score crosses
    zero (its long-run mean).

    Parameters
    ----------
    z : pandas.Series
        Z-score of the spread.
    entry : float, default 2.0
        Entry threshold in standard deviations (the "2-sigma" band).
    exit : float, default 0.0
        Exit band in standard deviations. Must be non-negative and below
        ``entry``.

    Returns
    -------
    pandas.Series
        Integer position state in ``{-1, 0, +1}``, indexed like ``z``.

    Raises
    ------
    ValueError
        If ``entry <= 0`` or ``exit`` is negative or not below ``entry``.
    """
    if entry <= 0:
        raise ValueError("entry must be positive.")
    if exit < 0 or exit >= entry:
        raise ValueError("exit must satisfy 0 <= exit < entry.")

    positions = np.zeros(len(z), dtype=int)
    state = 0
    z_values = z.to_numpy(dtype=float)
    for t, zt in enumerate(z_values):
        if not np.isfinite(zt):
            positions[t] = state
            continue
        if state == 0:
            if zt > entry:
                state = -1
            elif zt < -entry:
                state = 1
        elif state == -1:
            if zt <= exit:
                state = 0
        elif state == 1:  # noqa: SIM102 - explicit for readability
            if zt >= -exit:
                state = 0
        positions[t] = state
    return pd.Series(positions, index=z.index, name="position")


def build_positions(
    spread: pd.Series,
    entry: float = 2.0,
    exit: float = 0.0,
    mean: float | None = None,
    std: float | None = None,
) -> pd.DataFrame:
    """Convert a spread to z-score and then to position states.

    Parameters
    ----------
    spread : pandas.Series
        The spread series.
    entry : float, default 2.0
        Entry threshold passed to :func:`generate_signals`.
    exit : float, default 0.0
        Exit band passed to :func:`generate_signals`.
    mean, std : float or None, default None
        Standardisation moments passed to :func:`zscore`. Supply the formation
        moments to keep the trading window free of look-ahead bias.

    Returns
    -------
    pandas.DataFrame
        Columns ``spread``, ``zscore`` and ``position`` sharing ``spread``'s
        index.
    """
    z = zscore(spread, mean=mean, std=std)
    pos = generate_signals(z, entry=entry, exit=exit)
    return pd.DataFrame({"spread": spread, "zscore": z, "position": pos})
