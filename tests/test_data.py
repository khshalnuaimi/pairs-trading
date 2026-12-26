import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import pairs_trading.data as data
from pairs_trading.data import CLEAN_SCHEMA, _clean_panel, _ffill_interior, cache_path


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="B")


def test_cache_key_includes_min_coverage():
    # A different cleaning parameter must be a different cache entry, so a panel
    # cleaned at one coverage threshold is never silently reused for another.
    tickers = ("A", "B", "C")
    p_95 = cache_path(tickers, "2020-01-01", "2021-01-01", min_coverage=0.95)
    p_80 = cache_path(tickers, "2020-01-01", "2021-01-01", min_coverage=0.80)
    assert p_95 != p_80
    # Same parameters are deterministic (still content-addressed).
    p_95_again = cache_path(tickers, "2020-01-01", "2021-01-01", min_coverage=0.95)
    assert p_95 == p_95_again


def test_cache_key_includes_clean_schema(monkeypatch):
    # The cleaning-schema version is folded into the cache key, so bumping it
    # invalidates every previously cached panel (a panel cleaned under an older
    # policy maps to a different key and is re-cleaned, never silently reused).
    tickers = ("A", "B", "C")
    p_current = cache_path(tickers, "2020-01-01", "2021-01-01")
    monkeypatch.setattr(data, "CLEAN_SCHEMA", "v_other")
    p_other = cache_path(tickers, "2020-01-01", "2021-01-01")
    assert p_current != p_other
    # The shipped schema token is the current one.
    assert CLEAN_SCHEMA == "v5"


def test_clean_panel_never_backfills_leading_nans():
    # Asset B is a "late IPO": its first four days are missing. The rectangular
    # convenience filter must NOT inject any pre-IPO price; instead the panel
    # starts on B's first real date. No value of B may appear before that date.
    n = 10
    a = np.arange(100.0, 110.0)
    b = np.array([np.nan, np.nan, np.nan, np.nan, 200.0, 201.0, 202.0, 203.0, 204.0, 205.0])
    raw = pd.DataFrame({"A": a, "B": b}, index=_index(n))

    panel = _clean_panel(raw, min_coverage=0.5, coverage_filter=True)

    # Both tickers retained, panel trimmed to B's first valid date.
    assert list(panel.columns) == ["A", "B"]
    assert panel.index[0] == raw.index[4]
    # No fabricated history: the panel has no NaNs and B never shows a pre-start
    # (back-filled) price. B's true history starts at 200.0.
    assert panel.notna().all().all()
    assert panel["B"].min() >= 200.0
    # The pre-IPO dates are gone entirely (not back-filled into the panel).
    assert (panel.index >= raw.index[4]).all()


def test_clean_panel_forward_fills_interior_gaps_only():
    # In the exploration panel an interior gap carries the last *past* price.
    n = 10
    a = np.arange(100.0, 110.0)
    c = np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
    raw = pd.DataFrame({"A": a, "C": c}, index=_index(n))

    panel = _clean_panel(raw, min_coverage=0.5, coverage_filter=True)

    # The gap at index 2 is filled with the prior observation (11.0), never the
    # future one (13.0).
    assert panel["C"].iloc[2] == 11.0
    assert panel.notna().all().all()


def test_clean_panel_drops_low_coverage_ticker():
    # A ticker below min_coverage is dropped outright.
    n = 10
    a = np.arange(100.0, 110.0)
    sparse = np.array([np.nan] * 8 + [50.0, 51.0])  # 20% coverage
    raw = pd.DataFrame({"A": a, "SPARSE": sparse}, index=_index(n))

    panel = _clean_panel(raw, min_coverage=0.95, coverage_filter=True)

    assert list(panel.columns) == ["A"]
    assert panel.notna().all().all()


def test_ffill_interior_fills_only_interior_gaps():
    # Leading (pre-IPO) and trailing (post-delisting) gaps are NEVER filled;
    # only interior gaps (between two real prints) carry the last price forward.
    n = 8
    lead = np.array([np.nan, np.nan, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0])  # gap @3
    trail = np.array([1.0, 2.0, 3.0, np.nan, 5.0, np.nan, np.nan, np.nan])  # gap @3
    raw = pd.DataFrame({"LEAD": lead, "TRAIL": trail}, index=_index(n))

    out = _ffill_interior(raw)

    # Leading NaNs preserved (no future price flows backwards into pre-IPO dates).
    assert out["LEAD"].iloc[:2].isna().all()
    # Interior gap filled from the PAST observation (3.0), never the future (5.0).
    assert out["LEAD"].iloc[3] == 3.0
    assert out["TRAIL"].iloc[3] == 3.0
    # Trailing NaNs preserved: a delisted name's last price (5.0 @ idx4) is NOT
    # carried forward into its dead tail.
    assert out["TRAIL"].iloc[4] == 5.0
    assert out["TRAIL"].iloc[5:].isna().all()
    # Interior fill never invents a value the input did not bracket on both sides.
    assert out.equals(out.where(raw.notna()[::-1].cummax()[::-1]))


def test_clean_panel_never_forward_fills_trailing_delisting_gap():
    # A delisted ticker (real prices then a NaN tail) must not have its last
    # price carried forward. In the rectangular convenience path it is dropped
    # for not spanning the whole window — never resurrected with a stale price.
    n = 10
    a = np.arange(100.0, 110.0)
    # DEAD trades for the first 6 days then delists (trailing NaN tail).
    dead = np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, np.nan, np.nan, np.nan, np.nan])
    raw = pd.DataFrame({"A": a, "DEAD": dead}, index=_index(n))

    # coverage_filter=True (opt-in exploration convenience): rectangular panel,
    # DEAD dropped.
    panel = _clean_panel(raw, min_coverage=0.5, coverage_filter=True)
    assert list(panel.columns) == ["A"]
    assert panel.notna().all().all()

    # coverage_filter=False (backtest input): DEAD is KEPT but its tail stays
    # NaN -- the stale last price (15.0) is never carried forward.
    hygiene = _clean_panel(raw, min_coverage=0.5, coverage_filter=False)
    assert list(hygiene.columns) == ["A", "DEAD"]
    assert hygiene["DEAD"].iloc[:6].notna().all()
    assert hygiene["DEAD"].iloc[6:].isna().all()
    # 15.0 (the last real print) never appears in the dead tail.
    assert not (hygiene["DEAD"].iloc[6:] == 15.0).any()


def test_clean_panel_no_coverage_filter_keeps_all_columns():
    # With coverage_filter=False the default path applies NO
    # forward-looking coverage filter: even a sparse column is retained (the
    # backtest, not this function, decides the universe -- from formation only).
    n = 10
    a = np.arange(100.0, 110.0)
    sparse = np.array([np.nan] * 8 + [50.0, 51.0])  # 20% coverage
    raw = pd.DataFrame({"A": a, "SPARSE": sparse}, index=_index(n))

    panel = _clean_panel(raw, min_coverage=0.95, coverage_filter=False)
    assert list(panel.columns) == ["A", "SPARSE"]


def test_default_panel_depends_on_each_date_alone():
    # Cutting the raw panel at any date must give the same rows as cutting the
    # cleaned panel: no value may depend on what happens later.
    raw = pd.DataFrame(
        {
            "A": [1.0, np.nan, np.nan, 4.0, np.nan, 6.0, np.nan],
            "B": [np.nan, 2.0, np.nan, np.nan, 5.0, np.nan, np.nan],
        },
        index=_index(7),
    )
    full = _clean_panel(raw, min_coverage=0.95)
    # Only the dates on which no ticker has a price are dropped.
    pd.testing.assert_frame_equal(full, raw.iloc[[0, 1, 3, 4, 5]])
    for k in range(1, 8):
        cut = _clean_panel(raw.iloc[:k], min_coverage=0.95)
        pd.testing.assert_frame_equal(
            cut, full.loc[: raw.index[k - 1]], check_freq=False
        )


@pytest.mark.parametrize("use_cache", [True, False])
def test_use_cache_false_ignores_the_cache(monkeypatch, tmp_path, use_cache):
    close = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=_index(2))
    fake = types.ModuleType("yfinance")
    fake.download = lambda *a, **k: pd.concat({"Close": close}, axis=1)
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    written = []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path: written.append(path))
    data.load_prices(("A", "B"), cache_dir=tmp_path, use_cache=use_cache)
    assert len(written) == int(use_cache)

    # An existing cache file is read only with use_cache=True.
    cache_path(("A", "B"), "2018-01-01", "2022-12-31", tmp_path).touch()
    monkeypatch.setattr(pd, "read_parquet", lambda path: close * 9)
    prices = data.load_prices(("A", "B"), cache_dir=tmp_path, use_cache=use_cache).prices
    pd.testing.assert_frame_equal(prices, close * 9 if use_cache else close)


def _fake_yahoo(monkeypatch, close):
    """Answer downloads with ``close`` and keep parquet files in memory."""
    calls, files = [], {}
    fake = types.ModuleType("yfinance")

    def download(*args, **kwargs):
        calls.append(args)
        return pd.concat({"Close": close[0]}, axis=1)

    fake.download = download
    monkeypatch.setitem(sys.modules, "yfinance", fake)

    def to_parquet(self, path):
        files[path] = self.copy()
        path.touch()

    monkeypatch.setattr(pd.DataFrame, "to_parquet", to_parquet)
    monkeypatch.setattr(pd, "read_parquet", lambda path: files[path])
    return calls, files


@pytest.mark.parametrize("coverage_filter", [False, True])
@pytest.mark.parametrize("absent", [False, True])
def test_incomplete_download_warns_and_is_not_cached(
    monkeypatch, tmp_path, coverage_filter, absent
):
    # Yahoo times out for C and B. The panel is still returned, but it must not be
    # cached: the next call has to download again and then cache the full panel.
    full = pd.DataFrame({t: np.arange(1.0, 6.0) for t in "ABC"}, index=_index(5))
    partial = full.drop(columns=["B", "C"]) if absent else full.assign(B=np.nan, C=np.nan)
    close = [partial]
    calls, files = _fake_yahoo(monkeypatch, close)

    def load():
        return data.load_prices(
            ("C", "A", "B"), cache_dir=tmp_path, coverage_filter=coverage_filter
        )

    with pytest.warns(UserWarning, match="no prices for B, C over") as caught:
        result = load()
    # The warning points at the load_prices call, inside load().
    first = load.__code__.co_firstlineno
    assert caught[0].filename == __file__
    assert first < caught[0].lineno <= first + 3
    assert result.meta["missing"] == ["B", "C"]
    # The default panel keeps failed tickers as empty columns; the filter drops them.
    kept = ["A"] if coverage_filter or absent else ["A", "B", "C"]
    pd.testing.assert_frame_equal(result.prices, partial[kept], check_freq=False)
    assert not files and not list(tmp_path.iterdir())

    close[0] = full
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again, cached = load(), load()
    assert len(calls) == 2  # downloaded again, then served from the cache
    assert again.meta["missing"] == cached.meta["missing"] == []
    assert cached.meta["source"] == "cache"
    pd.testing.assert_frame_equal(cached.prices, full, check_freq=False)


def test_partly_missing_history_is_cached_without_warning(monkeypatch, tmp_path):
    # A late start or a gap is normal data, not a failed download. Yahoo's ticker
    # names are upper case whatever the caller typed.
    close = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [np.nan, np.nan, 5.0]}, index=_index(3))
    _, files = _fake_yahoo(monkeypatch, [close])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = data.load_prices(("a", "B"), cache_dir=tmp_path)
    assert result.meta["missing"] == []
    assert len(files) == 1


def test_download_without_any_price_raises(monkeypatch, tmp_path):
    close = pd.DataFrame({"A": [np.nan] * 3, "B": [np.nan] * 3}, index=_index(3))
    _, files = _fake_yahoo(monkeypatch, [close])
    with pytest.raises(RuntimeError, match="no prices"):
        data.load_prices(("A", "B"), cache_dir=tmp_path)
    assert not files
