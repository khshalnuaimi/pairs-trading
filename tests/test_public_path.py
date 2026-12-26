"""End-to-end test of the PUBLIC, documented workflow.

The README and the first two example scripts drive the library through one path::

    prices = load_prices(...).prices
    pairs  = select_pairs_distance(prices, formation=...)   # or engle_granger_pairs
    result = run_backtest(prices, pairs, formation=..., trading=...)

The unit tests elsewhere pin :func:`run_backtest` directly on hand-built panels,
which bypasses :func:`load_prices` entirely. The leak that must NOT exist is in
the loader: a coverage filter measured over the *whole* requested span (formation
+ trading) would drop a ticker because it is absent in the FUTURE (trading)
window — survivorship / future-availability look-ahead — before selection ever
runs. This module exercises the loader's real cleaning path (no network: a fake
``yfinance`` module is injected) and asserts the full documented pipeline is
leak-free by construction:

* a ticker fully present in formation but delisted mid-trading is eligible from
  formation, and contributes ZERO fabricated P&L in its dead tail;
* a ticker absent during formation is excluded from the selectable universe;
* the selectable universe is identical whether or not a name disappears in the
  future portion (no future-availability information changes selection); and
* the DEFAULT loader path does not drop a name purely for being missing in the
  future portion.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd

from pairs_trading.backtest import run_backtest
from pairs_trading.cointegration import engle_granger_pairs
from pairs_trading.data import load_prices
from pairs_trading.distance import select_pairs_distance


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2018-01-02", periods=n, freq="B")


def _install_fake_yfinance(monkeypatch, raw_close: pd.DataFrame) -> None:
    """Inject a fake ``yfinance`` whose ``download`` returns ``raw_close``.

    :func:`load_prices` does ``import yfinance as yf`` inside the function and
    reads ``raw["Close"]`` (a date x ticker frame) out of a multi-ticker, column-
    grouped download. The fake reproduces exactly that shape, so the loader runs
    its genuine cleaning path on our synthetic prices with no network access.
    """
    close = raw_close.copy()
    multi = pd.concat({"Close": close}, axis=1)  # MultiIndex columns: (Close, TICKER)

    def _download(tickers, **kwargs):  # noqa: ANN001, ANN003, ARG001
        return multi

    fake = types.ModuleType("yfinance")
    fake.download = _download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yfinance", fake)


def _synthetic_close(
    *,
    n_form: int,
    n_trade: int,
    delist_after: int | None,
    sparse_in_formation: bool,
) -> pd.DataFrame:
    """Build a raw close panel with A, B (clean) and DEAD / SPARSE probes.

    A and B form a tight, reverting pair so a distance pair actually trades.
    ``DEAD`` is fully present in formation but, when ``delist_after`` is set, goes
    NaN ``delist_after`` days into the trading window (a future delisting). When
    ``sparse_in_formation`` is set, ``SPARSE`` is entirely absent in the formation
    window (a late IPO — no formation observation at all, so formation-ineligible)
    yet dense through the trading window.
    """
    n = n_form + n_trade
    rng = np.random.default_rng(0)
    base = 100.0
    tt = np.arange(n_trade)

    a_form = base + rng.normal(0, 0.1, n_form)
    b_form = base + rng.normal(0, 0.1, n_form)
    a_trade = base + 3.0 * np.sin(2 * np.pi * tt / 40.0) + rng.normal(0, 0.1, n_trade)
    b_trade = base + rng.normal(0, 0.1, n_trade)
    a = np.concatenate([a_form, a_trade])
    b = np.concatenate([b_form, b_trade])

    cols: dict[str, np.ndarray] = {"A": a, "B": b}

    # DEAD tracks A tightly in formation (so DEAD/A is a genuine, low-SSD pair
    # that the distance selector picks), then in the trading window it carries a
    # sustained reverting excursion that keeps the pair IN a position right up to
    # the delisting day. After ``delist_after`` it goes NaN (a future delisting).
    # Holding a position into the dead tail makes the no-fabrication check
    # non-trivial: a naive trailing forward-fill WOULD have manufactured P&L.
    dead_form = a_form + rng.normal(0, 0.05, n_form)
    # A sustained one-sided excursion (then held) so the spread stays past the
    # entry band and the position does not flip back to flat before delisting.
    dead_trade = a_trade + 4.0 + rng.normal(0, 0.05, n_trade)
    dead = np.concatenate([dead_form, dead_trade])
    if delist_after is not None:
        dead[n_form + delist_after :] = np.nan
    cols["DEAD"] = dead

    if sparse_in_formation:
        # SPARSE is a late IPO: entirely NaN through formation, dense in trading.
        # It has NO formation observation, so it is formation-ineligible and must
        # never enter the selectable universe, no matter how clean its (future)
        # trading-window data looks.
        sparse = np.full(n, np.nan)
        sparse[n_form:] = base + rng.normal(0, 0.1, n_trade)
        cols["SPARSE"] = sparse

    return pd.DataFrame(cols, index=_index(n))


def test_public_path_default_loader_is_leak_free_end_to_end(monkeypatch, tmp_path):
    # The FULL documented pipeline (load_prices -> select -> run_backtest) on a
    # panel where DEAD is fully present in formation but delisted mid-trading and
    # SPARSE is formation-ineligible. Assert the public path is leak-free.
    n_form, n_trade, delist_after = 120, 120, 60
    raw = _synthetic_close(
        n_form=n_form,
        n_trade=n_trade,
        delist_after=delist_after,
        sparse_in_formation=True,
    )
    _install_fake_yfinance(monkeypatch, raw)

    # DEFAULT loader path (coverage_filter=False): nothing filled or dropped.
    data = load_prices(
        ("A", "B", "DEAD", "SPARSE"),
        start="2018-01-01",
        end="2019-12-31",
        cache_dir=tmp_path,
    )
    prices = data.prices

    # (d-pre) The default loader keeps the future-delisted name: it is NOT dropped
    # merely for being absent in the future (trading) portion. SPARSE, ineligible
    # only on FORMATION grounds, is also still present in the panel here — the
    # selector and the backtest exclude it from formation coverage, not the loader.
    assert "DEAD" in prices.columns
    assert "SPARSE" in prices.columns
    # DEAD's dead tail is preserved as NaN (never forward-filled into live quotes).
    assert prices["DEAD"].iloc[n_form + delist_after :].isna().all()
    assert prices["DEAD"].iloc[: n_form + delist_after].notna().all()

    # Selection runs on the documented input. Distance selection scores on the
    # formation slice only, so DEAD (eligible at formation) can be picked despite
    # dying later, while SPARSE (no formation observation, so below the coverage
    # rule) is dropped before scoring.
    pairs = select_pairs_distance(prices, n_top=5, formation=n_form)
    selectable = {p.asset1 for p in pairs} | {p.asset2 for p in pairs}

    # (a) DEAD is eligible from formation — it appears among selectable names.
    assert "DEAD" in selectable
    # (c) SPARSE, absent during formation, is excluded from the selectable
    #     universe: it has no formation observation, so the distance selector's
    #     coverage rule drops it before scoring. The backtest applies the same
    #     rule and would exclude it too.
    assert "SPARSE" not in selectable

    result = run_backtest(prices, pairs, formation=n_form, trading=n_trade)

    # Find a traded pair that involves DEAD to check its dead-tail P&L.
    dead_pairs = [p for p in result.pairs if "DEAD" in (p.asset1, p.asset2)]
    assert dead_pairs, "DEAD should be tradeable from formation."
    for pb in dead_pairs:
        # (b) ZERO fabricated P&L in the dead tail: pct_change of a NaN leg is
        #     NaN -> filled with 0, so the post-delisting days earn exactly zero,
        #     never a return manufactured from a stale carried-forward price.
        dead_tail = pb.returns.iloc[delist_after:]
        assert (dead_tail == 0.0).all()
        # Non-trivial: the position is still HELD through the dead tail, so a
        # naive trailing forward-fill WOULD have fabricated P&L here.
        assert (pb.positions.iloc[delist_after:] != 0).any()


def test_public_path_future_availability_does_not_change_universe(monkeypatch, tmp_path):
    # (d) The selectable universe must be IDENTICAL whether or not a name
    # disappears in the FUTURE (trading) portion. Build two panels that are
    # bit-identical over the formation window and differ only in whether DEAD
    # survives the trading window; the documented load->select pipeline must
    # choose the same pairs from both. If the loader's full-span coverage filter
    # were the default, the delisted-DEAD panel would silently drop DEAD before
    # selection — the leak this guards against.
    n_form, n_trade = 120, 120

    def _select(delist_after: int | None) -> list[tuple[str, str]]:
        raw = _synthetic_close(
            n_form=n_form,
            n_trade=n_trade,
            delist_after=delist_after,
            sparse_in_formation=False,
        )
        _install_fake_yfinance(monkeypatch, raw)
        # Distinct cache dir per call so neither run reads the other's cache.
        cache_dir = tmp_path / ("dead" if delist_after is not None else "alive")
        prices = load_prices(
            ("A", "B", "DEAD"),
            start="2018-01-01",
            end="2019-12-31",
            cache_dir=cache_dir,
        ).prices
        pairs = select_pairs_distance(prices, n_top=5, formation=n_form)
        return [(p.asset1, p.asset2) for p in pairs]

    survives = _select(delist_after=None)  # DEAD present for the whole span
    delisted = _select(delist_after=60)    # DEAD dies mid-trading (future info)

    # Identical selectable universe: the future delisting changed NOTHING about
    # which pairs are selectable, because the formation window is identical and
    # the default loader does not consult future coverage.
    assert survives == delisted
    assert any("DEAD" in pair for pair in delisted)


def test_public_path_gap_across_split_does_not_depend_on_resumption(monkeypatch, tmp_path):
    # X stops trading 17 days before the end of formation (93.3% coverage). Whether
    # it trades again later must not change its formation prices or the selection.
    n_form, n_trade = 252, 126
    n = n_form + n_trade
    rng = np.random.default_rng(11)
    a = np.cumsum(rng.normal(0, 0.012, n))
    log_prices = {
        "A": a,
        "A2": a + rng.normal(0, 0.01, n),
        "X": a + rng.normal(0, 0.01, n),
        "B": np.cumsum(rng.normal(0, 0.012, n)),
    }
    raw = 100 * np.exp(pd.DataFrame(log_prices, index=_index(n)))

    def _run(resume: int):
        close = raw.copy()
        close.iloc[n_form - 17 : resume, close.columns.get_loc("X")] = np.nan
        _install_fake_yfinance(monkeypatch, close)
        prices = load_prices(tuple(close.columns), cache_dir=tmp_path / str(resume)).prices
        return (
            prices.iloc[:n_form],
            engle_granger_pairs(prices, 0.05, formation=n_form),
            select_pairs_distance(prices, n_top=3, formation=n_form),
        )

    formation_a, coint_a, dist_a = _run(resume=n_form + 10)
    formation_b, coint_b, dist_b = _run(resume=n)
    pd.testing.assert_frame_equal(formation_a, formation_b)
    assert coint_a == coint_b
    assert dist_a == dist_b
    assert coint_a and not any("X" in (p.asset1, p.asset2) for p in coint_a + dist_a)
