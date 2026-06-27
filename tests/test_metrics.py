import numpy as np
import pandas as pd

from pairs_trading import metrics


def test_cumulative_return_compounds():
    r = pd.Series([0.10, -0.05, 0.02])
    expected = 1.10 * 0.95 * 1.02 - 1.0
    assert np.isclose(metrics.cumulative_return(r), expected)


def test_cumulative_return_empty():
    assert metrics.cumulative_return(pd.Series([], dtype=float)) == 0.0


def test_equity_curve_starts_above_one_with_gains():
    r = pd.Series([0.01, 0.01, 0.01])
    curve = metrics.equity_curve(r)
    assert np.isclose(curve.iloc[0], 1.01)
    assert np.isclose(curve.iloc[-1], 1.01**3)


def test_annualized_volatility_scales_with_sqrt_periods():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, size=1000))
    daily_std = r.std(ddof=1)
    ann = metrics.annualized_volatility(r, periods_per_year=252)
    assert np.isclose(ann, daily_std * np.sqrt(252))


def test_annualized_volatility_too_few_points():
    assert metrics.annualized_volatility(pd.Series([0.01])) == 0.0


def test_sharpe_of_constant_positive_return_is_zero_vol():
    # Constant returns => zero volatility => Sharpe defined as 0.0 here.
    r = pd.Series([0.001] * 50)
    assert metrics.sharpe_ratio(r) == 0.0


def test_sharpe_known_value():
    # Sharpe must equal mean/std * sqrt(periods) on the realised sample.
    rng = np.random.default_rng(42)
    r = pd.Series(rng.normal(0.0005, 0.01, size=2000))
    sharpe = metrics.sharpe_ratio(r, periods_per_year=252)
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert np.isclose(sharpe, expected)


def test_sharpe_positive_when_mean_positive():
    # A series with a strictly positive realised mean has a positive Sharpe.
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0, 0.01, size=2000))
    r = r - r.mean() + 0.001  # shift to a guaranteed positive mean of 0.001
    assert np.isclose(r.mean(), 0.001)
    assert metrics.sharpe_ratio(r) > 0


def test_max_drawdown_known_series():
    # Up 20%, then down to -50% from the peak.
    # curve: 1.0 -> 1.2 -> 0.6, drawdown = 0.6/1.2 - 1 = -0.5
    r = pd.Series([0.2, -0.5])
    assert np.isclose(metrics.max_drawdown(r), -0.5)


def test_max_drawdown_monotonic_up_is_zero():
    r = pd.Series([0.01, 0.02, 0.03])
    assert metrics.max_drawdown(r) == 0.0


def test_max_drawdown_catches_initial_loss():
    # An opening loss is a real drawdown measured against the starting equity of
    # 1.0. Without seeding the curve with 1.0 this read as 0.0 (the bug).
    assert np.isclose(metrics.max_drawdown(pd.Series([-0.10, 0.0])), -0.10)
    # A first-period loss followed by recovery still records the trough.
    assert np.isclose(metrics.max_drawdown(pd.Series([-0.20, 0.30])), -0.20)


def test_metrics_nan_policy_is_zero_fill():
    # Shared policy: a non-finite return counts as a flat (0) period and is kept,
    # so a NaN does not change compounded results or shorten the series.
    with_nan = pd.Series([0.01, np.nan, 0.02])
    without = pd.Series([0.01, 0.0, 0.02])
    assert np.isclose(metrics.cumulative_return(with_nan), metrics.cumulative_return(without))
    curve = metrics.equity_curve(with_nan)
    assert len(curve) == 3  # the NaN period is kept, not dropped
    assert np.isclose(curve.iloc[-1], 1.01 * 1.0 * 1.02)


def test_summarize_has_all_keys():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0003, 0.01, size=500))
    summary = metrics.summarize(r)
    assert set(summary) == {
        "cumulative_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "max_drawdown",
    }
    assert all(np.isfinite(v) for v in summary.values())
