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
IPOs, delistings). By default (``coverage_filter=False``) :func:`load_prices`
**leaves every gap missing**. It fills nothing and drops no ticker; it only drops
dates on which no ticker has a price. Whether a price is missing on a date
therefore never depends on later dates. Filling a gap only when the ticker trades again later would
let future trading change past values, and could decide which names are selected.

The later steps handle missing prices themselves. The selectors and
:func:`~pairs_trading.backtest.run_backtest` choose names from formation-window
coverage alone. The backtest keeps the current position on a day when a leg has
no price. If the tickers follow different trading calendars, a day on which only
some markets trade counts as missing for the others and can push them below
``min_coverage``. Align the calendars, or pass the same lower ``min_coverage`` to
the selector and the backtest.

If the download returns no prices at all for some tickers (for example, because
Yahoo timed out), :func:`load_prices` names them in a warning and does not cache the
panel, so the next call downloads again. It cannot detect a ticker for which only
part of the history is missing.

Yahoo's adjusted prices are rescaled by later dividends and splits. Rescaling a
ticker by a constant does not change selection or returns.

The loader also offers an **opt-in rectangular-panel convenience**
(``coverage_filter=True``) for pure exploration: tickers whose coverage over the
*entire requested window* is below ``min_coverage`` (default 95%) are dropped,
the panel is trimmed to a common rectangular window, and any column still ragged
after its interior gaps are forward-filled is dropped, yielding a clean dense
matrix. **This convenience
must never be used as backtest input.** Coverage over the whole requested span
mixes the formation and trading windows, so dropping a name because it is absent
in the *future* (trading) portion uses information unavailable at the
formation/trading decision point — a survivorship-style look-ahead leak. The
flag therefore defaults to ``False`` precisely so the documented
``load_prices(...).prices`` → ``select_*`` → ``run_backtest`` workflow cannot
introduce that leak.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pandas as pd

__all__ = [
    "CLEAN_SCHEMA",
    "DEFAULT_TICKERS",
    "PriceData",
    "cache_path",
    "load_prices",
]

# Version token for the cached panels. It is folded into the cache key so that
# changing the missing-data or caching policy invalidates every cached panel:
# a panel written under an older cleaning rule maps to a different key and is
# re-cleaned from source rather than silently reused.
#   v4 — the default panel leaves all gaps missing and only drops all-NaN rows.
#        The rectangular full-span coverage filter, which also fills interior
#        gaps, is opt-in (coverage_filter=True) and exploration-only.
#   v5 — same cleaning; incomplete downloads are no longer cached. Older entries
#        may lack tickers whose download failed.
CLEAN_SCHEMA = "v5"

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
        into the key so the default panel and the opt-in rectangular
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
    observations** of the same series; the last real price is carried forward into
    it. A plain :meth:`~pandas.DataFrame.ffill` would
    additionally fill *trailing* NaNs (dates after a series stops trading),
    propagating a delisted name's stale last price forward as if it were still
    live — a survivorship artefact. This helper fills interior gaps and then
    restores the trailing NaNs, so a dead series stays dead after its last real
    print. Leading NaNs are untouched by ``ffill`` to begin with (no prior
    observation to carry forward).

    Whether a gap is filled depends on whether the series trades again later, so
    this is used only for the exploration panel (``coverage_filter=True``).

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
    """Apply the missing-data policy to a raw price panel.

    See the module docstring for the full rationale.

    Parameters
    ----------
    prices : pandas.DataFrame
        Raw wide price panel, possibly containing NaNs.
    min_coverage : float
        Minimum fraction of non-missing observations a ticker must have to be
        retained (only applied when ``coverage_filter`` is ``True``).
    coverage_filter : bool, keyword-only, default False
        When ``False`` (the default), only drop rows that are all-NaN across
        every column. Gaps stay missing and no coverage filter is applied, so the
        panel may be ragged. When ``True`` (the opt-in exploration
        convenience), drop tickers below ``min_coverage`` and trim the panel to a
        common rectangular window of real prices; this uses full-span coverage
        and must not be used as backtest input.

    Returns
    -------
    pandas.DataFrame
        With ``coverage_filter=True``: a rectangular panel whose first row is the
        first date on which every retained ticker has a real (observed, never
        back-filled) price. With ``coverage_filter=False``: the same columns with
        every gap left missing.

    Notes
    -----
    With ``coverage_filter=True``, forward-fill is **interior only** (see
    :func:`_ffill_interior`): leading NaNs (pre-IPO) are never back-filled and
    trailing NaNs (post-delisting) are never forward-filled.
    """
    if not coverage_filter:
        # Fill nothing: whether a gap "ends" is only known later. No coverage
        # filter either; the backtest picks its universe from the formation window.
        return prices.dropna(axis=0, how="all")

    coverage = prices.notna().mean(axis=0)
    keep = coverage[coverage >= min_coverage].index
    panel = prices[keep].copy()
    if panel.empty or panel.shape[1] == 0:
        return panel
    # Forward-fill INTERIOR gaps only. Leading NaNs are never back-filled and
    # trailing NaNs are never carried forward, so no delisted price is propagated.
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
    # and any residual NaN rows, yielding a rectangular panel. This is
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
    the cache unless the download returns no prices for one or more requested
    tickers. In that case, a ``UserWarning`` names those tickers,
    ``meta["missing"]`` lists them and nothing is cached. If the cache file exists it is read directly and no network call is
    made. When the network is unavailable and no cache exists, a
    ``RuntimeError`` is raised with a clear message.

    By default (``coverage_filter=False``) missing prices stay missing and no
    ticker is dropped; only dates without any price are removed. The panel may
    therefore be ragged (late starters keep leading NaNs, delisted names keep
    trailing NaNs). It is **safe to feed straight into selection and the
    backtest**: whether a price is missing never depends on later dates, and which
    names are eligible to trade is decided from the formation window (see
    :func:`~pairs_trading.backtest.run_backtest`).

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
        and leave the cache untouched.
    min_coverage : float, default 0.95
        Minimum non-missing fraction for a ticker to be retained. Only consulted
        when ``coverage_filter=True``.
    coverage_filter : bool, default False
        When ``False`` (default), leave gaps missing — safe as backtest input.
        When ``True``, apply the full-span rectangular coverage filter for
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
        download returns no prices for any ticker.

    Warns
    -----
    UserWarning
        If the download returns no prices for some of the tickers.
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
            "missing": [],  # incomplete downloads are never cached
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
    # yfinance does not raise when single tickers fail: it returns them as all-NaN
    # columns. It also upper-cases ticker names.
    priced = {str(c).upper() for c in close.columns[close.notna().any()]}
    missing = sorted({t for t in tickers if t.upper() not in priced})
    if not priced:
        raise RuntimeError(
            f"yfinance returned no prices for {tickers} over {start}..{end}."
        )
    if missing:
        warnings.warn(
            f"yfinance returned no prices for {', '.join(missing)} over "
            f"{start}..{end}. Results will exclude those tickers. The panel is not cached, "
            "so the next call downloads again.",
            stacklevel=2,
        )
    panel = _clean_panel(close, min_coverage, coverage_filter=coverage_filter)

    if use_cache and not missing:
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
        "missing": missing,
    }
    return PriceData(panel, meta)
