r"""Formation/trading backtest engine for selected pairs.

The engine follows the standard pairs-trading protocol:

1. **Formation window.** Pairs are selected and, for the cointegration method,
   the hedge ratio is estimated. The z-score moments (mean, standard deviation
   of the spread) are also fixed on this window. The distance spread is
   normalised to the formation-start price, and the trading spread is held in
   those same coordinates so the fixed moments stay coherent out of sample.
2. **Trading window.** The fixed signals are applied out of sample. The
   position (from the *previous* day, to avoid look-ahead) drives a
   share-based, gross-exposure-normalised pair return.
3. **Aggregation.** Per-pair returns are equal-weighted into a portfolio return
   series, from which headline metrics are computed.

Capital / gross-exposure convention
------------------------------------
The position the signal takes is **long 1 share of leg 1, short ``beta`` shares
of leg 2** — exactly the hedge that defines the traded spread (``beta = 1`` for
the distance method). Its realised dollar P&L over day *t* is what those shares
actually earn, then normalised by the gross dollar exposure committed at the
start of the day so each pair carries **one unit of capital**:

* dollar P&L at *t* = ``pos_{t-1} * (P1_{t-1} * r1_t - beta * P2_{t-1} * r2_t)``,
  where ``r1_t = P1_t / P1_{t-1} - 1`` and ``r2_t`` likewise;
* gross exposure at *t-1* = ``P1_{t-1} + |beta| * P2_{t-1}``;
* per-unit-capital return at *t* = dollar P&L / gross exposure.

Equivalently this is ``pos_{t-1} * (v1_{t-1} * r1_t - v2_{t-1} * r2_t)`` with the
**price-level-dependent** dollar leg weights
``v1_{t-1} = P1_{t-1} / (P1_{t-1} + |beta| P2_{t-1})`` (long leg 1) and
``v2_{t-1} = beta * P2_{t-1} / (P1_{t-1} + |beta| P2_{t-1})`` (short leg 2). The
sign of ``beta`` is preserved (a negative hedge ratio is a long-long spread)
while the ``|beta|`` denominator keeps gross exposure at 1.0 regardless of sign.

The P&L legs are computed on **the same price series the traded spread is
defined on**, so the position's P&L and its signal never disagree about what is
being held:

* **Cointegration**: the residual spread is built on *raw* prices, so P&L uses
  raw ``P1``, ``P2`` and the fitted ``beta``. It therefore genuinely depends on
  both ``beta`` *and* the price levels — this is the cointegrating hedge (1 share
  leg 1 vs ``beta`` shares leg 2), which is hedge-ratio/spread-neutral, **not**
  dollar-neutral unless ``beta * P2 == P1``.
* **Distance**: the spread is built on prices *normalised to the shared
  formation-start base*, so P&L uses those same normalised series with
  ``beta = 1``. Because both legs start at 1.0 by construction and distance
  selects pairs that track closely, the book is dollar-neutral near formation
  (long ``P1n / (P1n + P2n)``, short ``P2n / (P1n + P2n)``, equal when
  ``P1n == P2n``); gross exposure is normalised to 1.0 throughout.

A short-spread position (``-1``) is the negative of the long-spread return.
Positions are lagged one period, so a signal observed at the close of day *t*
earns the move from that close to the close of day *t+1*. This assumes that the
trade fills at the close that produced the signal.

On a day when a leg has no price the signal is undefined and the position is
kept. For valuation only, the last price is carried across the gap: the missing
leg's move is booked when it trades again, the other leg's moves daily. After the
last day in the window on which both legs have a price, the pair earns zero.
Returns inside a gap therefore depend on whether the leg trades again; selection
and positions do not.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import pandas as pd

from . import metrics
from .cointegration import CointResult
from .distance import PairScore
from .signals import build_positions, distance_spread, residual_spread

__all__ = [
    "BacktestResult",
    "PairBacktest",
    "run_backtest",
]

PairLike = PairScore | CointResult


@dataclass
class PairBacktest:
    """Per-pair backtest output.

    Attributes
    ----------
    asset1, asset2 : str
        Tickers of the two legs.
    method : str
        Selection method that produced the pair.
    hedge_ratio : float
        Hedge ratio used to build the spread. ``1.0`` for the distance method
        (a simple normalised-price difference).
    returns : pandas.Series
        Daily per-unit-capital returns of the pair over the trading window
        (share-based dollar P&L normalised by gross exposure to one unit of
        capital; see the module docstring).
    positions : pandas.Series
        Position state in ``{-1, 0, +1}`` over the trading window.
    metrics : dict of str to float
        Headline metrics for this pair's return series.
    """

    asset1: str
    asset2: str
    method: str
    hedge_ratio: float
    returns: pd.Series
    positions: pd.Series
    metrics: dict[str, float]


@dataclass
class BacktestResult:
    """Portfolio-level backtest output.

    Attributes
    ----------
    portfolio_returns : pandas.Series
        Equal-weighted daily portfolio return over the trading window.
    equity_curve : pandas.Series
        Compounded equity curve starting at 1.0.
    metrics : dict of str to float
        Headline portfolio metrics.
    pairs : list of PairBacktest
        Per-pair results.
    formation : int
        Number of rows used for the formation window.
    trading : int
        Number of rows used for the trading window.
    """

    portfolio_returns: pd.Series
    equity_curve: pd.Series
    metrics: dict[str, float]
    pairs: list[PairBacktest] = field(default_factory=list)
    formation: int = 0
    trading: int = 0


def _pair_spread(
    pair: PairLike,
    formation_prices: pd.DataFrame,
    trading_prices: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, float, pd.Series, pd.Series]:
    """Build formation/trading spreads and the trading-window P&L legs.

    The returned ``trade_p1`` and ``trade_p2`` are the **exact price series the
    traded spread is defined on**, so the position's P&L and its signal cannot
    disagree about what is being held: raw prices for cointegration, prices
    normalised to the shared formation-start base for distance.

    Parameters
    ----------
    pair : PairScore or CointResult
        The selected pair.
    formation_prices, trading_prices : pandas.DataFrame
        Price panels for the formation and trading windows.

    Returns
    -------
    tuple
        ``(formation_spread, trading_spread, hedge_ratio, trade_p1, trade_p2)``,
        where ``trade_p1``/``trade_p2`` are the leg price series (in the spread's
        own coordinates) used to compute the share-based P&L.
    """
    a1, a2 = pair.asset1, pair.asset2
    if isinstance(pair, CointResult):
        beta = pair.hedge_ratio
        intercept = pair.intercept
        form = residual_spread(
            formation_prices[a1], formation_prices[a2], beta, intercept
        )
        trade = residual_spread(
            trading_prices[a1], trading_prices[a2], beta, intercept
        )
        # Cointegration spread lives on RAW prices, so the P&L legs are raw.
        return form, trade, beta, trading_prices[a1], trading_prices[a2]
    # Distance: normalise BOTH windows to the formation-start price so the
    # trading spread continues in the same coordinates the formation moments
    # were estimated in (Gatev-style single base). Without the shared base the
    # formation mean/std would be applied to a differently-rebased series.
    form_a1 = formation_prices[a1]
    form_a2 = formation_prices[a2]
    base1 = float(form_a1.loc[form_a1.first_valid_index()])
    base2 = float(form_a2.loc[form_a2.first_valid_index()])
    base = (base1, base2)
    form = distance_spread(form_a1, form_a2, base=base)
    trade = distance_spread(trading_prices[a1], trading_prices[a2], base=base)
    # Distance spread lives on NORMALISED prices, so the P&L legs are the same
    # normalised series (beta = 1). Returns are scale-invariant, so dividing by
    # the base does not change r1/r2 — but the gross-exposure weights DO depend
    # on the normalised levels, which is the dollar-neutral-near-formation book.
    trade_p1 = trading_prices[a1] / base1
    trade_p2 = trading_prices[a2] / base2
    return form, trade, 1.0, trade_p1, trade_p2


def _pair_returns(
    positions: pd.Series,
    p1: pd.Series,
    p2: pd.Series,
    hedge_ratio: float,
) -> pd.Series:
    """Share-based, gross-exposure-normalised daily returns for one pair.

    Implements the convention documented in the module docstring. The position
    holds 1 share of leg 1 and ``beta = hedge_ratio`` shares of leg 2 (``beta``
    short on a ``+1`` long-spread position). With lagged price levels
    ``P1_{t-1}``, ``P2_{t-1}`` and simple returns ``r1_t``, ``r2_t``:

    * dollar P&L_t   = ``pos_{t-1} * (P1_{t-1} * r1_t - beta * P2_{t-1} * r2_t)``
    * gross_{t-1}    = ``P1_{t-1} + |beta| * P2_{t-1}``
    * return_t       = dollar P&L_t / gross_{t-1}

    so each pair carries exactly one unit of gross capital. The P&L therefore
    depends on both ``beta`` *and* the price levels. A ``-1`` position negates
    the ``+1`` return; positions are lagged one day to avoid look-ahead bias.

    Parameters
    ----------
    positions : pandas.Series
        Position state over the trading window.
    p1, p2 : pandas.Series
        Leg price series **in the coordinates the traded spread is defined on**
        (raw for cointegration, formation-start-normalised for distance), aligned
        to the trading-window index.
    hedge_ratio : float
        Fitted hedge ratio ``beta`` for the pair. ``1.0`` for distance pairs.

    Returns
    -------
    pandas.Series
        Daily pair returns aligned to the trading-window index.
    """
    beta = hedge_ratio
    # Carry the last price across gaps, so the move over a gap is not lost, but
    # only up to the last day on which both legs have a price.
    live = (p1 + p2).bfill().notna()
    p1 = p1.ffill().where(live)
    p2 = p2.ffill().where(live)
    p1_prev = p1.shift(1)
    p2_prev = p2.shift(1)
    # fill_method=None: never forward-fill a delisted leg before differencing,
    # so a post-last-print NaN stays NaN (-> zero P&L below) regardless of the
    # installed pandas version. pandas <3 would otherwise pad by default and
    # fabricate dead-tail returns.
    r1 = p1.pct_change(fill_method=None)
    r2 = p2.pct_change(fill_method=None)
    # Share-based dollar P&L of (long 1 share leg1, short beta shares leg2)
    # divided by the gross dollar exposure committed at t-1 (one unit of
    # capital). The legs are weighted by their own price LEVELS, so the P&L is
    # not a pure beta multiplier of (r1 - r2): it genuinely depends on prices.
    dollar_pnl = p1_prev * r1 - beta * p2_prev * r2
    gross = p1_prev + abs(beta) * p2_prev
    unit_return = dollar_pnl / gross
    lagged = positions.shift(1).fillna(0)
    return (lagged * unit_return).fillna(0.0).rename("pair_return")


def run_backtest(
    prices: pd.DataFrame,
    pairs: list[PairLike],
    formation: int,
    trading: int | None = None,
    *,
    entry: float = 2.0,
    exit: float = 0.0,
    min_coverage: float = 0.95,
    periods_per_year: int = metrics.TRADING_DAYS_PER_YEAR,
) -> BacktestResult:
    """Backtest selected pairs over a formation/trading split.

    Universe / availability convention
    ----------------------------------
    **The tradeable universe is selected from the FORMATION window only; no
    future information enters the selection.** After the formation/trading split,
    a ticker is *formation-eligible* iff it has at least ``min_coverage`` of its
    formation-window observations (i.e. it was present and trading densely enough
    to estimate a spread and its z-score moments at the decision point). Both
    windows are then restricted to the formation-eligible universe, and any pair
    with a leg outside it is dropped. Coverage over the *trading* window is never
    consulted to decide who is in the universe — doing so would use future
    availability to choose what to trade, a survivorship-style look-ahead leak.

    A ticker that is formation-eligible but later stops trading mid-way through
    the trading window keeps its real prices up to its last print and trailing
    NaNs thereafter (the data layer never carries a delisted price forward; see
    :mod:`pairs_trading.data`). Its post-last-print days therefore produce **no**
    fabricated P&L: the share-based return is built from ``pct_change`` of the
    leg prices, which is NaN once the series goes NaN and is filled with ``0.0``,
    so the dead name simply contributes a flat (zero) return after it stops
    trading rather than a return manufactured from a stale carried-forward price.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel covering at least ``formation + 1`` rows. The first
        ``formation`` rows define the formation window; the next ``trading``
        rows (or the remainder) define the out-of-sample trading window.
    pairs : list of PairScore or CointResult
        Pairs to trade, typically the output of
        :func:`~pairs_trading.distance.select_pairs_distance` or
        :func:`~pairs_trading.cointegration.engle_granger_pairs`.
    formation : int
        Number of rows in the formation window.
    trading : int or None, default None
        Number of rows in the trading window. ``None`` uses all rows after the
        formation window.
    entry : float, default 2.0
        Entry threshold (in standard deviations) for the signal state machine.
    exit : float, default 0.0
        Exit band (in standard deviations) for the signal state machine.
    min_coverage : float, default 0.95
        Minimum fraction of non-missing formation-window observations for a
        ticker to be formation-eligible (in the tradeable universe). Decided on
        the formation window alone — never the trading window.
    periods_per_year : int, default 252
        Annualization factor for the metrics.

    Returns
    -------
    BacktestResult
        Portfolio and per-pair results.

    Raises
    ------
    ValueError
        If ``pairs`` is empty, ``formation`` is not positive, the panel is too
        short to provide a non-empty trading window, or no supplied pair has both
        legs in the formation-eligible universe.
    """
    if not pairs:
        raise ValueError("No pairs supplied to backtest.")
    if formation <= 0:
        raise ValueError("formation must be a positive integer.")
    if formation >= len(prices):
        raise ValueError(
            f"formation ({formation}) must be smaller than the panel length "
            f"({len(prices)}) to leave a trading window."
        )

    # The selectors return ticker names as strings; match them here.
    prices = prices.set_axis([str(c) for c in prices.columns], axis=1)
    pairs = [replace(p, asset1=str(p.asset1), asset2=str(p.asset2)) for p in pairs]
    formation_prices = prices.iloc[:formation]
    trade_end = formation + trading if trading is not None else len(prices)
    trading_prices = prices.iloc[formation:trade_end]
    if trading_prices.empty:
        raise ValueError("Trading window is empty; check formation/trading sizes.")

    # Select the tradeable universe from FORMATION coverage ONLY. A ticker is
    # eligible iff it has >= min_coverage non-missing formation observations;
    # trading-window availability is deliberately NOT consulted (using it would
    # be survivorship-style look-ahead). Restrict BOTH windows to that universe
    # and drop any pair with a leg that was not formation-eligible.
    formation_coverage = formation_prices.notna().mean(axis=0)
    universe = formation_coverage[formation_coverage >= min_coverage].index
    formation_prices = formation_prices[universe]
    trading_prices = trading_prices[universe]
    universe_set = set(universe)
    pairs = [
        pair
        for pair in pairs
        if pair.asset1 in universe_set and pair.asset2 in universe_set
    ]
    if not pairs:
        raise ValueError(
            "No supplied pair has both legs in the formation-eligible universe "
            f"(min_coverage={min_coverage} over the {formation}-row formation "
            "window)."
        )

    pair_results: list[PairBacktest] = []
    return_frames: list[pd.Series] = []

    for pair in pairs:
        form_spread, trade_spread, hedge_ratio, trade_p1, trade_p2 = _pair_spread(
            pair, formation_prices, trading_prices
        )
        mean = float(form_spread.mean())
        std = float(form_spread.std(ddof=1))
        if std == 0.0:
            # Degenerate formation spread: cannot standardise, skip this pair.
            continue
        frame = build_positions(
            trade_spread, entry=entry, exit=exit, mean=mean, std=std
        )
        returns = _pair_returns(
            frame["position"], trade_p1, trade_p2, hedge_ratio
        )
        pair_results.append(
            PairBacktest(
                asset1=pair.asset1,
                asset2=pair.asset2,
                method=getattr(pair, "method", "unknown"),
                hedge_ratio=hedge_ratio,
                returns=returns,
                positions=frame["position"],
                metrics=metrics.summarize(returns, periods_per_year=periods_per_year),
            )
        )
        return_frames.append(returns.rename(f"{pair.asset1}-{pair.asset2}"))

    if not return_frames:
        raise ValueError("No tradable pairs survived formation (all spreads degenerate).")

    returns_matrix = pd.concat(return_frames, axis=1).fillna(0.0)
    portfolio_returns = returns_matrix.mean(axis=1).rename("portfolio_return")

    return BacktestResult(
        portfolio_returns=portfolio_returns,
        equity_curve=metrics.equity_curve(portfolio_returns),
        metrics=metrics.summarize(portfolio_returns, periods_per_year=periods_per_year),
        pairs=pair_results,
        formation=formation,
        trading=len(trading_prices),
    )
