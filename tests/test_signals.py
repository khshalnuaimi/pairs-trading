import numpy as np
import pandas as pd
import pytest

from pairs_trading import signals


def test_zscore_standardizes():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    z = signals.zscore(s)
    assert np.isclose(z.mean(), 0.0, atol=1e-12)
    assert np.isclose(z.std(ddof=1), 1.0)


def test_zscore_with_fixed_moments():
    s = pd.Series([10.0, 12.0, 14.0])
    z = signals.zscore(s, mean=12.0, std=2.0)
    assert list(z) == [-1.0, 0.0, 1.0]


def test_zscore_zero_std_raises():
    with pytest.raises(ValueError):
        signals.zscore(pd.Series([5.0, 5.0, 5.0]))


def test_distance_spread_zero_for_identical_series():
    p = pd.Series(np.linspace(10, 20, 50))
    spread = signals.distance_spread(p, p * 2.0)
    assert np.allclose(spread, 0.0, atol=1e-12)


def test_distance_spread_shared_base_keeps_coordinates():
    # Pinning both windows to a shared base keeps the trading spread in the same
    # coordinate system the formation moments were estimated in. With a supplied
    # base the trading-window leg is divided by the FORMATION-start price, not
    # rebased to its own first value.
    full = pd.Series(np.linspace(100.0, 130.0, 60), name="A")
    other = pd.Series(np.full(60, 50.0), name="B")
    base = (float(full.iloc[0]), float(other.iloc[0]))  # 100.0, 50.0

    trade_a = full.iloc[40:]
    trade_b = other.iloc[40:]
    shared = signals.distance_spread(trade_a, trade_b, base=base)
    # Expected: trade_a / 100 - trade_b / 50, NOT rebased to trade_a's own start.
    expected = trade_a / 100.0 - trade_b / 50.0
    pd.testing.assert_series_equal(shared, expected, check_names=False)
    # The default (no base) path rebases to the window's own first value, which
    # for this rising series gives a different, smaller spread.
    own = signals.distance_spread(trade_a, trade_b)
    assert not np.allclose(shared.to_numpy(), own.to_numpy())


def test_residual_spread_formula():
    p1 = pd.Series([10.0, 11.0, 12.0])
    p2 = pd.Series([5.0, 5.0, 6.0])
    spread = signals.residual_spread(p1, p2, hedge_ratio=2.0, intercept=1.0)
    # p1 - (1 + 2*p2)
    assert list(spread) == [10 - 11, 11 - 11, 12 - 13]


def test_state_machine_enters_short_above_entry():
    # z goes above +2, then reverts to 0.
    z = pd.Series([0.0, 1.0, 2.5, 1.0, 0.0, -0.5])
    pos = signals.generate_signals(z, entry=2.0, exit=0.0)
    # Enter short (-1) at index 2 (z=2.5 > 2). Stay short while z>0 (index 3),
    # exit to flat at index 4 (z<=0).
    assert list(pos) == [0, 0, -1, -1, 0, 0]


def test_state_machine_enters_long_below_negative_entry():
    z = pd.Series([0.0, -1.0, -2.5, -1.0, 0.0, 0.5])
    pos = signals.generate_signals(z, entry=2.0, exit=0.0)
    # Enter long (+1) at index 2 (z=-2.5 < -2). Hold while z<0, exit when z>=0.
    assert list(pos) == [0, 0, 1, 1, 0, 0]


def test_state_machine_holds_until_zero_cross():
    # Spike above +entry, stays positive but below entry; should remain short.
    z = pd.Series([3.0, 1.5, 1.0, 0.5, -0.1])
    pos = signals.generate_signals(z, entry=2.0, exit=0.0)
    assert list(pos) == [-1, -1, -1, -1, 0]


def test_state_machine_exit_band():
    # With exit=0.5, a short closes once z<=0.5.
    z = pd.Series([3.0, 1.0, 0.4, -1.0])
    pos = signals.generate_signals(z, entry=2.0, exit=0.5)
    assert list(pos) == [-1, -1, 0, 0]


def test_state_machine_no_signal_when_within_band():
    z = pd.Series([0.0, 0.5, 1.0, -1.0, 1.5])
    pos = signals.generate_signals(z, entry=2.0)
    assert list(pos) == [0, 0, 0, 0, 0]


def test_generate_signals_validates_params():
    z = pd.Series([0.0, 1.0])
    with pytest.raises(ValueError):
        signals.generate_signals(z, entry=0.0)
    with pytest.raises(ValueError):
        signals.generate_signals(z, entry=2.0, exit=2.0)
    with pytest.raises(ValueError):
        signals.generate_signals(z, entry=2.0, exit=-0.1)


def test_build_positions_returns_frame():
    s = pd.Series(np.concatenate([np.zeros(5), [5.0, 4.0, 1.0, -0.5]]))
    frame = signals.build_positions(s, entry=2.0, exit=0.0)
    assert list(frame.columns) == ["spread", "zscore", "position"]
    assert set(frame["position"].unique()) <= {-1, 0, 1}
