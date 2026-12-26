r"""Distance-based pair selection (sum of squared deviations).

The distance method, popularised by Gatev, Goetzmann & Rouwenhorst (2006) and
re-examined by Do & Faff (2010), normalises each price series to a common
starting value and measures how tightly two normalised series track each other
over a *formation* window. Tightness is scored by the sum of squared deviations
(SSD):

.. math::

    \\mathrm{SSD}(i, j) = \\sum_t \\bigl(\\tilde P_{i,t} - \\tilde P_{j,t}\\bigr)^2,

where :math:`\\tilde P` is the normalised price. The pairs with the smallest SSD
are selected for trading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "PairScore",
    "normalize_prices",
    "select_pairs_distance",
    "ssd_matrix",
]


@dataclass(frozen=True)
class PairScore:
    """A selected pair and its formation-window score.

    Attributes
    ----------
    asset1, asset2 : str
        Ticker symbols of the two legs, ordered as they appear in the panel.
    score : float
        Method-specific score. For the distance method this is the SSD (lower
        is better).
    method : str
        Selection method that produced the score (``"distance"``).
    """

    asset1: str
    asset2: str
    score: float
    method: str = "distance"


def normalize_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Normalise each price series so it starts at 1.0.

    Each column is divided by its first valid, strictly-positive observation.
    A column with no positive observation (all NaN, all zero, or only
    non-positive values) has no usable base and is dropped: keeping it would
    produce an all-NaN normalised series that silently scores 0 SSD against
    everything.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel (rows = dates, columns = tickers).

    Returns
    -------
    pandas.DataFrame
        Panel rebased to 1.0 at each column's first valid positive observation.
        Columns lacking a positive base are dropped.

    Raises
    ------
    ValueError
        If the panel is empty, or no column has a usable positive base.
    """
    if prices.empty:
        raise ValueError("Cannot normalize an empty price panel.")

    def _base(col: pd.Series) -> float:
        positive = col[(col > 0.0) & col.notna()]
        if positive.empty:
            return float("nan")
        return float(positive.iloc[0])

    base = prices.apply(_base)
    usable = base[base.notna()].index
    if len(usable) == 0:
        raise ValueError("No price column has a positive base to normalise on.")
    return prices[usable].div(base[usable], axis=1)


def ssd_matrix(prices: pd.DataFrame, min_overlap: int = 2) -> pd.DataFrame:
    """Pairwise sum-of-squared-deviations matrix over normalised prices.

    The SSD is summed only over dates where *both* legs are observed. Pairs with
    fewer than ``min_overlap`` overlapping observations get ``+inf`` (not 0): a
    naive ``nansum`` would score a non-overlapping or all-missing pair as 0 and
    rank it as the tightest pair, which is exactly backwards.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel for the formation window. Prices are normalised
        internally before differencing, so raw (un-normalised) prices are the
        expected input.
    min_overlap : int, default 2
        Minimum number of jointly-observed dates a pair must share. Pairs below
        this threshold are scored ``+inf`` so they sort to the bottom and are
        excluded by :func:`select_pairs_distance`.

    Returns
    -------
    pandas.DataFrame
        Symmetric ``n_tickers x n_tickers`` matrix of SSD values with a zero
        diagonal. Entry ``[i, j]`` is the SSD between the normalised series of
        tickers ``i`` and ``j``, or ``+inf`` if their overlap is too small.
    """
    norm = normalize_prices(prices)
    values = norm.to_numpy(dtype=float)
    n = values.shape[1]
    ssd = np.zeros((n, n), dtype=float)
    for i in range(n):
        diff = values[:, i][:, None] - values[:, i + 1 :]
        sq = diff * diff
        valid = np.isfinite(sq)
        overlap = valid.sum(axis=0)
        col_ssd = np.where(overlap > 0, np.nansum(sq, axis=0), np.inf)
        # Too little joint history: the SSD is not comparable, exclude the pair.
        col_ssd = np.where(overlap >= min_overlap, col_ssd, np.inf)
        ssd[i, i + 1 :] = col_ssd
        ssd[i + 1 :, i] = col_ssd
    return pd.DataFrame(ssd, index=norm.columns, columns=norm.columns)


def select_pairs_distance(
    prices: pd.DataFrame,
    n_top: int = 20,
    formation: int | None = None,
    min_overlap: int = 2,
    min_coverage: float = 0.95,
) -> list[PairScore]:
    """Select the ``n_top`` pairs with the smallest formation-window SSD.

    Pairs with too little joint history (SSD ``+inf``; see :func:`ssd_matrix`)
    are excluded, so a non-overlapping or all-missing pair can never rank as the
    tightest. The SSD is a sum over shared dates, so a ticker with a short history
    would also score low; tickers below ``min_coverage`` are dropped first. Smaller
    gaps still lower the score slightly.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel. If ``formation`` is given, only the first
        ``formation`` rows are used to score pairs.
    n_top : int, default 20
        Number of pairs to return, ordered by ascending SSD.
    formation : int or None, default None
        Length of the formation window in rows. ``None`` uses the whole panel.
    min_overlap : int, default 2
        Minimum jointly-observed dates a pair must share to be eligible, passed
        through to :func:`ssd_matrix`.
    min_coverage : float, default 0.95
        Minimum fraction of non-missing formation-window observations for a
        ticker to be scored, the same rule and default as
        :func:`~pairs_trading.backtest.run_backtest`. Pass the same
        ``formation`` and ``min_coverage`` to both functions.

    Returns
    -------
    list of PairScore
        The selected pairs, sorted from lowest to highest SSD. Pairs with an
        infinite (excluded) score are never returned, so the list has at most
        ``min(n_top, n_eligible_pairs)`` entries.

    Raises
    ------
    ValueError
        If fewer than two tickers are available, ``n_top`` is not positive, or no
        ticker reaches ``min_coverage``.
    """
    if prices.shape[1] < 2:
        raise ValueError("Need at least two tickers to form a pair.")
    if n_top <= 0:
        raise ValueError("n_top must be a positive integer.")

    window = prices.iloc[:formation] if formation is not None else prices
    window = window.loc[:, window.notna().mean(axis=0) >= min_coverage]
    ssd = ssd_matrix(window, min_overlap=min_overlap)
    cols = [str(c) for c in ssd.columns]
    ssd_values = ssd.to_numpy(dtype=float)

    scores: list[PairScore] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            score = float(ssd_values[i, j])
            if not np.isfinite(score):
                # Excluded pair (insufficient overlap / no usable base).
                continue
            scores.append(PairScore(cols[i], cols[j], score))

    scores.sort(key=lambda p: p.score)
    return scores[:n_top]
