from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from pairs_trading import cointegration
from pairs_trading.backtest import run_backtest
from pairs_trading.distance import PairScore


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2019-01-01", periods=n, freq="B")


def test_cointegrated_pair_is_detected():
    # Shared stochastic trend + stationary noise => cointegrated.
    rng = np.random.default_rng(0)
    n = 500
    common = np.cumsum(rng.normal(0, 1, n)) + 100.0
    p1 = common + rng.normal(0, 0.5, n)
    p2 = 0.5 * common + rng.normal(0, 0.5, n)
    panel = pd.DataFrame({"A": p1, "B": p2}, index=_index(n))

    pairs = cointegration.engle_granger_pairs(panel, pvalue_threshold=0.05)
    assert len(pairs) == 1
    res = pairs[0]
    assert {res.asset1, res.asset2} == {"A", "B"}
    assert res.adf_pvalue < 0.05
    assert res.method == "cointegration"
    # Hedge ratio should be finite and non-trivial.
    assert np.isfinite(res.hedge_ratio)


def test_independent_random_walks_are_not_cointegrated():
    rng = np.random.default_rng(123)
    n = 500
    p1 = np.cumsum(rng.normal(0, 1, n)) + 100.0
    p2 = np.cumsum(rng.normal(0, 1, n)) + 100.0  # independent walk
    panel = pd.DataFrame({"A": p1, "B": p2}, index=_index(n))

    pairs = cointegration.engle_granger_pairs(panel, pvalue_threshold=0.05)
    assert pairs == []


def test_engle_granger_pair_recovers_hedge_ratio():
    # p1 = 3 + 2*p2 + small stationary noise: beta ~ 2, intercept ~ 3.
    rng = np.random.default_rng(5)
    n = 600
    p2 = np.cumsum(rng.normal(0, 1, n)) + 50.0
    noise = rng.normal(0, 0.1, n)
    p1 = 3.0 + 2.0 * p2 + noise
    res = cointegration.engle_granger_pair(
        pd.Series(p1, name="A", index=_index(n)),
        pd.Series(p2, name="B", index=_index(n)),
    )
    # Preferred ordering should regress A on B.
    assert res.asset1 == "A"
    assert res.asset2 == "B"
    assert np.isclose(res.hedge_ratio, 2.0, atol=0.05)
    assert np.isclose(res.intercept, 3.0, atol=0.5)
    assert res.adf_pvalue < 0.01


def test_threshold_filters_out_weak_pairs():
    rng = np.random.default_rng(9)
    n = 500
    common = np.cumsum(rng.normal(0, 1, n)) + 100.0
    panel = pd.DataFrame(
        {
            "A": common + rng.normal(0, 0.5, n),
            "B": common + rng.normal(0, 0.5, n),
            "C": np.cumsum(rng.normal(0, 1, n)) + 100.0,  # independent
        },
        index=_index(n),
    )
    strict = cointegration.engle_granger_pairs(panel, pvalue_threshold=0.01)
    loose = cointegration.engle_granger_pairs(panel, pvalue_threshold=0.99)
    # A-B is the only genuinely cointegrated pair.
    assert {p.asset1 for p in strict} | {p.asset2 for p in strict} == {"A", "B"}
    # A looser threshold cannot select fewer pairs than a stricter one.
    assert len(loose) >= len(strict)


def test_constant_series_fails_gracefully_not_indexerror():
    # A constant ("dead") series makes the cointegrating regression rank
    # deficient. The single-pair API must raise a caught ValueError, and the
    # batch API must skip the pair rather than crashing with an IndexError.
    n = 200
    rng = np.random.default_rng(2)
    live = np.cumsum(rng.normal(0, 1, n)) + 100.0
    flat = np.full(n, 42.0)

    with pytest.raises(ValueError):
        cointegration.engle_granger_pair(
            pd.Series(live, name="LIVE", index=_index(n)),
            pd.Series(flat, name="FLAT", index=_index(n)),
        )

    panel = pd.DataFrame({"LIVE": live, "FLAT": flat}, index=_index(n))
    # Should not raise; the degenerate pair is simply skipped.
    pairs = cointegration.engle_granger_pairs(panel, pvalue_threshold=0.99)
    assert pairs == []


def test_pvalue_uses_engle_granger_critical_values():
    # The reported p-value comes from statsmodels.coint (EG critical values),
    # not a naive residual ADF. Cross-check it matches coint() directly.
    from statsmodels.tsa.stattools import coint

    rng = np.random.default_rng(0)
    n = 500
    common = np.cumsum(rng.normal(0, 1, n)) + 100.0
    p1 = common + rng.normal(0, 0.5, n)
    p2 = 0.5 * common + rng.normal(0, 0.5, n)
    res = cointegration.engle_granger_pair(
        pd.Series(p1, name="A", index=_index(n)),
        pd.Series(p2, name="B", index=_index(n)),
    )
    # Recompute the EG p-value for the preferred ordering directly.
    y = p1 if res.asset1 == "A" else p2
    x = p2 if res.asset1 == "A" else p1
    _, expected_p, _ = coint(y, x, trend="c", autolag="AIC")
    assert np.isclose(res.adf_pvalue, expected_p)


def _tested(panel: pd.DataFrame, **kwargs) -> set[frozenset[str]]:
    # The threshold accepts every tested pair, so this shows what was tested.
    pairs = cointegration.engle_granger_pairs(panel, pvalue_threshold=1.01, **kwargs)
    return {frozenset((p.asset1, p.asset2)) for p in pairs}


def test_short_history_tickers_are_dropped():
    # Of the 252 formation days, C has 240 observations (just above the 95% rule),
    # D has 239 (just below it) and IPO has 5.
    rng = np.random.default_rng(0)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (378, 5)), axis=0))
    panel = pd.DataFrame(walks, columns=["A", "B", "C", "D", "IPO"], index=_index(378))
    for name, missing in {"C": 12, "D": 13, "IPO": 247}.items():
        panel.iloc[:missing, panel.columns.get_loc(name)] = np.nan
    assert _tested(panel, formation=252) == {frozenset(p) for p in ("AB", "AC", "BC")}


@pytest.mark.parametrize("min_coverage", [0.95, 0.75, 1.0])
def test_coverage_rule_matches_backtest(min_coverage):
    # Of 100 formation days, V misses the first 5 (exactly 95%), W the last 5 and
    # X 20 in the middle. Y is complete but stops trading soon after formation.
    rng = np.random.default_rng(3)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (160, 6)), axis=0))
    panel = pd.DataFrame(walks, columns=list("ABVWXY"), index=_index(160))
    for name, rows in {
        "V": slice(0, 5),
        "W": slice(95, 100),
        "X": slice(40, 60),
        "Y": slice(105, None),
    }.items():
        panel.iloc[rows, panel.columns.get_loc(name)] = np.nan
    every_pair = [PairScore(a, b, 0.0) for a, b in combinations(panel.columns, 2)]
    traded = run_backtest(panel, every_pair, formation=100, min_coverage=min_coverage).pairs
    assert _tested(panel, formation=100, min_coverage=min_coverage) == {
        frozenset((p.asset1, p.asset2)) for p in traded
    }


def test_default_coverage_rule_keeps_fully_covered_panel_unchanged():
    # With no missing prices, the result is every pair test, sorted by p-value.
    rng = np.random.default_rng(1)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (252, 5)), axis=0))
    panel = pd.DataFrame(walks, columns=list("ABCDE"), index=_index(252))
    cols = list(panel.columns)
    expected = [
        cointegration.engle_granger_pair(panel[a], panel[b])
        for i, a in enumerate(cols)
        for b in cols[i + 1 :]
    ]
    expected.sort(key=lambda r: r.adf_pvalue)
    assert cointegration.engle_granger_pairs(panel, pvalue_threshold=1.01) == expected


def test_one_or_no_ticker_with_enough_history():
    rng = np.random.default_rng(2)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (252, 3)), axis=0))
    panel = pd.DataFrame(walks, columns=list("ABC"), index=_index(252))
    panel.iloc[:200, 1:] = np.nan
    assert cointegration.engle_granger_pairs(panel, pvalue_threshold=1.01) == []
    panel.iloc[:200] = np.nan
    with pytest.raises(ValueError, match="min_coverage"):
        cointegration.engle_granger_pairs(panel)


def test_infinite_price_skips_only_that_ticker():
    rng = np.random.default_rng(5)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (120, 3)), axis=0))
    panel = pd.DataFrame(walks, columns=list("ABC"), index=_index(120))
    panel.iloc[50, 2] = np.inf
    assert _tested(panel) == {frozenset("AB")}
