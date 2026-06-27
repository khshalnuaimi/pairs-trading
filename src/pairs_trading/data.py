"""Price-data acquisition and caching.

Fetches adjusted daily closing prices for a set of tickers from Yahoo Finance
(via :mod:`yfinance`) and assembles them into a wide price panel: one column per
ticker, indexed by date. Results are cached to ``data/`` under a content-addressed
key so repeated runs do not hit the network.

``yfinance`` and ``pyarrow`` are optional dependencies (the ``examples`` extra).
The core library — selection, signals, backtest, metrics — never imports this
module, so it works on any in-memory price panel without a network connection.

Missing-data policy
-------------------
Yahoo Finance occasionally returns gaps (holidays differ across listings, late
IPOs, delistings). The policy is deliberately leak-free: **no future price may
ever flow backwards into an earlier date, and no price from after a name stops
trading is ever carried forward as if it were still live.** Concretely:

1. Forward-fill *interior* gaps only — a missing day **between two real
   observations** carries the last observed price forward, which uses only past
   information. Leading NaNs (dates before an asset had any price, e.g. a late
   IPO) are **never** back-filled, and trailing NaNs (dates after an asset stops
   trading, e.g. a delisting) are **never** forward-filled. Carrying a delisted
   name's stale last price forward would fabricate live quotes and P&L out of a
   dead series — exactly the kind of survivorship artefact this module refuses.
2. Rows that are NaN for *every* column (a non-trading date across the whole
   panel) are dropped.

That is the **default** :func:`load_prices` output (``coverage_filter=False``):
leak-free per-series hygiene with the panel left possibly ragged (late starters
keep their leading NaNs, delisted names keep their trailing NaNs). It is safe to
feed straight into selection and the backtest because **no future availability
ever decides which names are in the panel** — the backtest picks its tradeable
universe from the FORMATION window alone (see
:func:`~pairs_trading.backtest.run_backtest`), and the selectors score on the
formation slice only.

The loader also offers an **opt-in rectangular-panel convenience**
(``coverage_filter=True``) for pure exploration: tickers whose coverage over the
*entire requested window* is below ``min_coverage`` (default 95%) are dropped,
the panel is trimmed to a common rectangular window, and any column still ragged
after interior fill is dropped, yielding a clean dense matrix. **This convenience
must never be used as backtest input.** Coverage over the whole requested span
mixes the formation and trading windows, so dropping a name because it is absent
in the *future* (trading) portion uses information unavailable at the
formation/trading decision point — a survivorship-style look-ahead leak. The
flag therefore defaults to ``False`` precisely so the documented
``load_prices(...).prices`` → ``select_*`` → ``run_backtest`` workflow cannot
introduce that leak by construction.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

__all__ = [
    "CLEAN_SCHEMA",
    "DEFAULT_TICKERS",
    "PriceData",
    "cache_path",
    "load_prices",
]

# Version token for the cleaning schema. It is folded into the cache key so that
# changing the missing-data policy invalidates every previously cached panel:
# a panel written under an older cleaning rule maps to a different key and is
# re-cleaned from source rather than silently reused.
#   v1 — coverage filter over the FULL panel + plain ``ffill`` (filled trailing
#        gaps, carrying a delisted name's last price forward); superseded.
#   v2 — interior-only forward-fill (no leading back-fill, no trailing
#        forward-fill); the FULL-span coverage filter was still the load_prices
#        DEFAULT, so the documented load->select->backtest path silently dropped
#        names absent in the future (trading) window — a survivorship leak;
#        superseded.
#   v3 — leak-free hygiene is the DEFAULT (interior-only fill, drop all-NaN rows,
#        NO full-span coverage filter); the rectangular full-span coverage filter
#        is opt-in (coverage_filter=True) and exploration-only, so the default
#        load_prices output is safe to feed into the backtest with no future-
#        availability look-ahead.
CLEAN_SCHEMA = "v3"

# A liquid, sector-diversified sample of large-cap S&P 500 constituents.
# Chosen to include several intuitively related pairs (e.g. KO/PEP, V/MA,
# XOM/CVX, HD/LOW, GS/MS) so that example studies surface real co-movement.
DEFAULT_TICKERS: tuple[str, ...] = (
    # Consumer staples / beverages
    "KO", "PEP", "PG", "CL", "WMT", "COST",
    # Payments / financials
    "V", "MA", "JPM", "BAC", "GS", "MS",
    # Energy
    "XOM", "CVX", "COP", "SLB",
    # Technology
    "AAPL", "MSFT", "GOOGL", "INTC", "AMD", "CSCO",
    # Healthcare
    "JNJ", "PFE", "MRK", "ABBV",
    # Home improvement / retail
    "HD", "LOW", "TGT",
    # Telecom
    "T", "VZ",
)

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class PriceData:
    """Lightweight container pairing a price panel with its metadata.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide panel of adjusted close prices (rows = dates, columns = tickers).
    meta : dict
        Free-form metadata describing how the panel was produced (tickers,
        date range, source, coverage filtering).
    """

    def __init__(self, prices: pd.DataFrame, meta: dict[str, object]) -> None:
        self.prices = prices
        self.meta = meta

    @property
    def tickers(self) -> list[str]:
        """Tickers retained in the panel.

        Returns
        -------
        list of str
            Column labels of the price panel.
        """
        return list(self.prices.columns)

    def __repr__(self) -> str:
        start = self.prices.index.min()
        end = self.prices.index.max()
        return (
            f"PriceData(tickers={len(self.prices.columns)}, "
            f"rows={len(self.prices)}, range={start:%Y-%m-%d}..{end:%Y-%m-%d})"
        )


def cache_path(
    tickers: tuple[str, ...],
    start: str,
    end: str,
    cache_dir: Path | str = DATA_DIR,
    *,
    min_coverage: float = 0.95,
    coverage_filter: bool = False,
) -> Path:
    """Content-addressed cache path for a fetch request.

    The key includes every parameter that changes the *cleaned* panel — tickers,
    date range, the cleaning parameters ``min_coverage`` and ``coverage_filter``,
    and the cleaning-schema version :data:`CLEAN_SCHEMA` — so two different
    cleaning settings (or two different cleaning policies) map to two different
    cache entries, and any stale cache written under an older key is simply
    bypassed, never silently reused. Bumping :data:`CLEAN_SCHEMA` therefore
    invalidates every pre-existing cached panel automatically.

    Parameters
    ----------
    tickers : tuple of str
        Requested tickers.
    start, end : str
        ISO date strings (``YYYY-MM-DD``) bounding the request.
    cache_dir : pathlib.Path or str, default ``<repo>/data``
        Directory under which the cache file lives.
    min_coverage : float, default 0.95
        Cleaning parameter folded into the key, so a different coverage filter
        is a different cache entry.
    coverage_filter : bool, default False
        Whether the rectangular full-span coverage filter was applied. Folded
        into the key so the leak-free default panel and the opt-in rectangular
        panel never collide in the cache.

    Returns
    -------
    pathlib.Path
        Path to a ``.parquet`` file whose name is a SHA-256 digest of the
        request parameters.
    """
    key = json.dumps(
        {
            "schema": CLEAN_SCHEMA,
            "tickers": sorted(tickers),
            "start": start,
            "end": end,
            "min_coverage": min_coverage,
            "coverage_filter": coverage_filter,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"prices_{digest}.parquet"


def _ffill_interior(prices: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill *interior* gaps only — never leading or trailing NaNs.

    An interior gap is a missing observation that lies **between two real
    observations** of the same series; carrying the last real price forward into
    it uses only past information. A plain :meth:`~pandas.DataFrame.ffill` would
    additionally fill *trailing* NaNs (dates after a series stops trading),
    propagating a delisted name's stale last price forward as if it were still
    live — a survivorship artefact. This helper fills interior gaps and then
    restores the trailing NaNs, so a dead series stays dead after its last real
    print. Leading NaNs are untouched by ``ffill`` to begin with (no prior
    observation to carry forward), so no future price ever leaks backwards.

    Parameters
    ----------
    prices : pandas.DataFrame
        Wide price panel, possibly containing NaNs.

    Returns
    -------
    pandas.DataFrame
        Panel with interior gaps forward-filled; leading and trailing NaNs are
        preserved exactly as in the input.
    """
    filled = prices.ffill()
    # A position is "interior" for a column iff it lies at or before that
    # column's LAST valid observation. Anything strictly after the last real
    # print is trailing and must remain NaN (do not carry a dead price forward).
    not_after_last = prices.notna()[::-1].cummax()[::-1]
    return filled.where(not_after_last)


def _clean_panel(
    prices: pd.DataFrame,
    min_coverage: float,
    *,
    coverage_filter: bool = False,
) -> pd.DataFrame:
    """Apply the leak-free missing-data policy to a raw price panel.

    The policy never lets a future price flow backwards into an earlier date,
    and never carries a delisted name's last price forward as if it were still
    trading. See the module docstring for the full rationale.

    Parameters
    ----------
    prices : pandas.DataFrame
        Raw wide price panel, possibly containing NaNs.
    min_coverage : float
        Minimum fraction of non-missing observations a ticker must have to be
        retained (only applied when ``coverage_filter`` is ``True``).
    coverage_filter : bool, keyword-only, default False
        When ``False`` (the default, and the mode backed by :func:`load_prices`),
        perform leak-free per-series hygiene only (interior-gap fill, drop rows
        that are all-NaN across every column) and apply **no** forward-looking
        coverage filter — the panel may stay ragged and the backtest decides its
        universe from the formation window alone rather than from coverage over
        the whole requested span. When ``True`` (the opt-in exploration
        convenience), drop tickers below ``min_coverage`` and trim the panel to a
        common rectangular window of real prices; this uses full-span coverage
        and must not be used as backtest input.

    Returns
    -------
    pandas.DataFrame
        With ``coverage_filter=True``: a rectangular panel whose first row is the
        first date on which every retained ticker has a real (observed, never
        back-filled) price. With ``coverage_filter=False``: the same columns with
        interior gaps filled and leading/trailing gaps preserved.

    Notes
    -----
    Forward-fill is **interior only** (see :func:`_ffill_interior`): leading NaNs
    (pre-IPO) are never back-filled and trailing NaNs (post-delisting) are never
    forward-filled, so no fabricated price ever enters the panel.
    """
    if not coverage_filter:
        # Leak-free per-series hygiene only: interior-gap fill (no leading
        # back-fill, no trailing forward-fill), then drop rows that are NaN for
        # every column. No coverage filter — the caller (the backtest) chooses
        # its universe from the formation window, never from full-span coverage.
        if prices.empty or prices.shape[1] == 0:
            return prices.copy()
        panel = _ffill_interior(prices)
        return panel.dropna(axis=0, how="all")

    coverage = prices.notna().mean(axis=0)
    keep = coverage[coverage >= min_coverage].index
    panel = prices[keep].copy()
    if panel.empty or panel.shape[1] == 0:
        return panel
    # Forward-fill INTERIOR gaps only (uses past information). Leading NaNs are
    # never back-filled and trailing NaNs are never carried forward, so no future
    # price leaks backwards and no delisted price is propagated.
    panel = _ffill_interior(panel)
    # Start the panel at the latest first-valid date across retained tickers, so
    # every column has a real (never back-filled) price from row 0. This trims
    # the pre-history of late-starting assets instead of fabricating it.
    first_valid = panel.apply(lambda col: col.first_valid_index())
    if first_valid.notna().any():
        common_start = first_valid.dropna().max()
        panel = panel.loc[common_start:]
    # Drop any column still holding a NaN (a leading gap that survived the trim,
    # or a trailing gap from an early delisting that interior fill left in place)
    # and any residual NaN rows, yielding a rectangular leak-free panel. This is
    # a stand-alone-loader convenience: it never fabricates the delisted name's
    # missing tail, it simply excludes a name that is not present for the whole
    # rectangular window.
    panel = panel.dropna(axis=1, how="any")
    panel = panel.dropna(axis=0, how="any")
    return panel


def load_prices(
    tickers: tuple[str, ...] = DEFAULT_TICKERS,
    start: str = "2018-01-01",
    end: str = "2022-12-31",
    *,
    cache_dir: Path | str = DATA_DIR,
    use_cache: bool = True,
    min_coverage: float = 0.95,
    coverage_filter: bool = False,
) -> PriceData:
    """Load adjusted close prices, using the local cache when available.

    On a cache miss, prices are downloaded with :mod:`yfinance` and written to
    the cache. If the cache file exists it is read directly and no network call
    is made. When the network is unavailable and no cache exists, a
    ``RuntimeError`` is raised with a clear message.

    The default (``coverage_filter=False``) applies **leak-free per-series
    hygiene only** — interior-gap forward-fill (never leading back-fill, never
    trailing forward-fill) plus dropping rows that are NaN across every column —
    and applies **no** coverage filter. The returned panel may therefore be
    ragged (late starters keep leading NaNs, delisted names keep trailing NaNs),
    and it is **safe to feed straight into selection and the backtest**: which
    names are eligible to trade is decided from the formation window alone (see
    :func:`~pairs_trading.backtest.run_backtest`), never from future
    availability. This is why the documented ``load_prices(...).prices`` →
    ``select_*`` → ``run_backtest`` workflow cannot introduce future-availability
    look-ahead.

    .. warning::

       ``coverage_filter=True`` is an **exploration-only convenience**, not a
       backtest input. It drops every ticker whose coverage over the *entire
       requested window* is below ``min_coverage`` and trims the panel to a dense
       rectangular matrix. Because that coverage is measured over the whole span
       (formation **and** trading), it uses future availability to decide the
       universe — a survivorship-style look-ahead leak. Use it for ad-hoc
       inspection of a clean dense panel; **never** pass its output into
       :func:`~pairs_trading.backtest.run_backtest`.

    Parameters
    ----------
    tickers : tuple of str, default :data:`DEFAULT_TICKERS`
        Tickers to fetch.
    start, end : str
        ISO date strings (``YYYY-MM-DD``) bounding the request, inclusive of
        ``start`` and exclusive of ``end`` per the Yahoo Finance convention.
    cache_dir : pathlib.Path or str, default ``<repo>/data``
        Directory used for caching. Created if missing.
    use_cache : bool, default True
        If True, read from / write to the cache. If False, always re-download
        (and still write the result to the cache for later reuse).
    min_coverage : float, default 0.95
        Minimum non-missing fraction for a ticker to be retained. Only consulted
        when ``coverage_filter=True``.
    coverage_filter : bool, default False
        When ``False`` (default), leak-free hygiene only — safe as backtest
        input. When ``True``, apply the full-span rectangular coverage filter for
        exploration only (see the warning above); **do not** feed its output to a
        backtest.

    Returns
    -------
    PriceData
        The cleaned price panel and its metadata.

    Raises
    ------
    RuntimeError
        If a download is required but :mod:`yfinance` is not installed, or the
        download returns no data.
    """
    cache_dir = Path(cache_dir)
    path = cache_path(
        tickers,
        start,
        end,
        cache_dir,
        min_coverage=min_coverage,
        coverage_filter=coverage_filter,
    )

    if use_cache and path.exists():
        # Cached panels are written ALREADY CLEANED (see the write path below)
        # and keyed by ``min_coverage`` and ``coverage_filter``, so the stored
        # panel can be trusted as-is without re-running ``_clean_panel`` on read.
        prices = pd.read_parquet(path)
        meta = {
            "tickers": list(prices.columns),
            "start": start,
            "end": end,
            "source": "cache",
            "cache_path": str(path),
            "min_coverage": min_coverage,
            "coverage_filter": coverage_filter,
        }
        return PriceData(prices, meta)

    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "yfinance is required to download prices but is not installed. "
            "Install the examples extra (`uv sync --extra examples`) or supply "
            "a cached parquet file. The core library does not need yfinance."
        ) from exc

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    if raw is None or len(raw) == 0:
        raise RuntimeError(
            f"yfinance returned no data for {tickers} over {start}..{end}."
        )

    # With auto_adjust=True and multiple tickers, the close prices live under
    # the "Close" top-level column as a (date x ticker) frame.
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"].copy()
    else:
        # Single-ticker download collapses to a flat frame.
        close = raw[["Close"]].copy()
        close.columns = [tickers[0]]

    close = close.sort_index()
    panel = _clean_panel(close, min_coverage, coverage_filter=coverage_filter)

    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            # Cache the ALREADY-CLEANED panel (clean once on write, trust on
            # read), under a key that includes ``min_coverage`` and
            # ``coverage_filter``.
            panel.to_parquet(path)
        except (OSError, ImportError):  # pragma: no cover - read-only FS fallback
            # Read-only filesystem or missing parquet engine: proceed without
            # caching rather than failing the fetch.
            pass

    meta = {
        "tickers": list(panel.columns),
        "start": start,
        "end": end,
        "source": "yfinance",
        "cache_path": str(path),
        "min_coverage": min_coverage,
        "coverage_filter": coverage_filter,
        "dropped": sorted(set(tickers) - set(panel.columns)),
    }
    return PriceData(panel, meta)
