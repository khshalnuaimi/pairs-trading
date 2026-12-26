r"""Engle-Granger cointegration-based pair selection.

Two non-stationary (I(1)) price series are *cointegrated* if some linear
combination of them is stationary (I(0)). Engle & Granger (1987) give a simple
two-step test:

1. Estimate the long-run relationship by ordinary least squares (OLS):

   .. math:: P_{1,t} = \\alpha + \\beta\\, P_{2,t} + \\varepsilon_t,

   where :math:`\\beta` is the *hedge ratio*.

2. Test the OLS residuals :math:`\\hat\\varepsilon_t` for a unit root. Rejecting
   the unit-root null is evidence that the residual spread is stationary, i.e.
   that the pair is cointegrated.

A subtlety on the test statistic. A plain augmented Dickey-Fuller (ADF) test on
the residuals uses the *wrong* critical values: the residuals come from a
regression that itself estimated the cointegrating vector, which shifts the null
distribution (Engle & Granger 1987; MacKinnon 2010). The selection decision here
therefore uses :func:`statsmodels.tsa.stattools.coint`, which runs the
augmented Engle-Granger test and returns the correct MacKinnon p-value. The
reported ``hedge_ratio`` and ``intercept`` still come from the explicit OLS fit,
so the traded spread ``P1 - (alpha + beta * P2)`` matches the quantity tested.

Both orderings of a pair are tested (regressing 1 on 2 and 2 on 1) because OLS
is not symmetric; the ordering with the stronger evidence (smaller p-value) is
reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

__all__ = [
    "CointResult",
    "engle_granger_pair",
    "engle_granger_pairs",
]


@dataclass(frozen=True)
class CointResult:
    r"""Outcome of an Engle-Granger test on one ordered pair.

    Attributes
    ----------
    asset1, asset2 : str
        Tickers of the dependent and independent legs of the OLS regression,
        i.e. ``asset1 = alpha + hedge_ratio * asset2 + residual``.
    hedge_ratio : float
        OLS slope :math:`\\beta` on ``asset2``.
    intercept : float
        OLS intercept :math:`\\alpha`.
    adf_pvalue : float
        MacKinnon p-value from the augmented Engle-Granger cointegration test
        (:func:`statsmodels.tsa.stattools.coint`) on the two legs. Smaller means
        stronger evidence of cointegration. Despite the name ``adf_pvalue``, it
        carries the correct EG critical values, not naive ADF ones.
    adf_stat : float
        Engle-Granger test statistic for the pair.
    method : str
        Selection method (``"cointegration"``).
    """

    asset1: str
    asset2: str
    hedge_ratio: float
    intercept: float
    adf_pvalue: float
    adf_stat: float
    method: str = "cointegration"

    @property
    def score(self) -> float:
        """Selection score: the Engle-Granger p-value (lower is better).

        Returns
        -------
        float
            ``adf_pvalue``, exposed under the common ``score`` name so
            cointegration results interoperate with distance ``PairScore``s.
        """
        return self.adf_pvalue


def _ordered_test(y: pd.Series, x: pd.Series) -> tuple[float, float, float, float]:
    """Run one ordered Engle-Granger step: OLS hedge ratio + EG cointegration test.

    The p-value comes from :func:`statsmodels.tsa.stattools.coint` (augmented
    Engle-Granger with the correct MacKinnon critical values for residuals from
    an estimated cointegrating vector). The hedge ratio and intercept come from
    an explicit OLS fit so the reported spread matches the tested quantity.

    Parameters
    ----------
    y : pandas.Series
        Dependent variable (regressand).
    x : pandas.Series
        Independent variable (regressor); an intercept is added internally.

    Returns
    -------
    tuple of float
        ``(hedge_ratio, intercept, eg_stat, eg_pvalue)``.

    Raises
    ------
    ValueError
        If either input holds an infinite value, or is constant (no variation),
        which makes the cointegrating regression rank-deficient and the test
        meaningless.
    """
    y_arr = y.to_numpy(dtype=float)
    x_arr = x.to_numpy(dtype=float)
    if not (np.isfinite(y_arr).all() and np.isfinite(x_arr).all()):
        raise ValueError("Non-finite prices: cointegration test is undefined.")
    # A constant regressor or regressand makes the EG regression rank-deficient.
    # ``add_constant`` would otherwise silently emit a single column (no slope
    # term) and the params lookup would IndexError. Reject it cleanly instead.
    if np.ptp(x_arr) == 0.0 or np.ptp(y_arr) == 0.0:
        raise ValueError("Constant input series: cointegration test is undefined.")

    # OLS for the hedge ratio. ``has_constant="add"`` guarantees a two-column
    # design (intercept + slope) even on near-degenerate inputs, so the params
    # indexing below is always valid.
    x_const = sm.add_constant(x_arr, has_constant="add")
    model = sm.OLS(y_arr, x_const).fit()
    intercept = float(model.params[0])
    hedge_ratio = float(model.params[1])

    # Augmented Engle-Granger test for the selection decision (trend="c" matches
    # the intercept in the cointegrating regression). Returns the t-statistic
    # and the MacKinnon p-value with EG-appropriate critical values.
    eg_stat, eg_pvalue, _ = coint(y_arr, x_arr, trend="c", autolag="AIC")
    return hedge_ratio, intercept, float(eg_stat), float(eg_pvalue)


def engle_granger_pair(p1: pd.Series, p2: pd.Series) -> CointResult:
    """Engle-Granger test on a single pair, choosing the better ordering.

    Both regressions (``p1`` on ``p2`` and ``p2`` on ``p1``) are estimated and
    the ordering with the smaller Engle-Granger p-value is returned.

    Parameters
    ----------
    p1, p2 : pandas.Series
        Aligned price series for the two legs. They are aligned on their common
        index and rows with any missing value are dropped before testing.

    Returns
    -------
    CointResult
        Test outcome for the preferred ordering.

    Raises
    ------
    ValueError
        If fewer than three overlapping observations remain after alignment, or
        a series is constant or holds an infinite value.
    """
    joined = pd.concat([p1, p2], axis=1, join="inner").dropna()
    if len(joined) < 3:
        raise ValueError("Need at least three overlapping observations to test a pair.")
    name1 = str(p1.name)
    name2 = str(p2.name)
    s1 = joined.iloc[:, 0]
    s2 = joined.iloc[:, 1]

    beta_a, alpha_a, stat_a, pval_a = _ordered_test(s1, s2)
    beta_b, alpha_b, stat_b, pval_b = _ordered_test(s2, s1)

    if pval_a <= pval_b:
        return CointResult(name1, name2, beta_a, alpha_a, pval_a, stat_a)
    return CointResult(name2, name1, beta_b, alpha_b, pval_b, stat_b)


def engle_granger_pairs(
    prices: pd.DataFrame,
    pvalue_threshold: float = 0.05,
    formation: int | None = None,
    min_coverage: float = 0.95,
) -> list[CointResult]:
    """Select cointegrated pairs by the Engle-Granger two-step test.

    Tickers below ``min_coverage`` are dropped first, because the test is
    unreliable with few observations. Every unordered pair of the remaining
    columns is tested over the formation window. Pairs whose preferred-ordering
    Engle-Granger p-value is below ``pvalue_threshold`` are returned, sorted from
    most to least significant. Pairs that cannot be tested (for example a constant
    series or an infinite price) are skipped.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel. If ``formation`` is given, only the first
        ``formation`` rows are used.
    pvalue_threshold : float, default 0.05
        Pairs with an Engle-Granger p-value below this are selected.
    formation : int or None, default None
        Length of the formation window in rows. ``None`` uses the whole panel.
    min_coverage : float, default 0.95
        Minimum fraction of non-missing formation-window observations for a
        ticker to be tested, the same rule and default as
        :func:`~pairs_trading.backtest.run_backtest`. Pass the same
        ``formation`` and ``min_coverage`` to both functions.

    Returns
    -------
    list of CointResult
        Selected pairs sorted by ascending Engle-Granger p-value (strongest first).

    Raises
    ------
    ValueError
        If ``prices`` has fewer than two columns, or no ticker reaches
        ``min_coverage``. If only one does, the list is empty.
    """
    if prices.shape[1] < 2:
        raise ValueError("Need at least two tickers to form a pair.")

    window = prices.iloc[:formation] if formation is not None else prices
    window = window.loc[:, window.notna().mean(axis=0) >= min_coverage]
    if window.empty:
        raise ValueError(
            f"No ticker reaches min_coverage={min_coverage} in the "
            f"{len(window)}-row formation window."
        )
    cols = list(window.columns)

    results: list[CointResult] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            try:
                res = engle_granger_pair(window[cols[i]], window[cols[j]])
            except (ValueError, np.linalg.LinAlgError):
                # Degenerate or rank-deficient pair: skip rather than abort.
                continue
            if res.adf_pvalue < pvalue_threshold:
                results.append(res)

    results.sort(key=lambda r: r.adf_pvalue)
    return results
