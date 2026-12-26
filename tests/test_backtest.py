import numpy as np
import pandas as pd
import pytest

from pairs_trading import backtest
from pairs_trading.backtest import run_backtest
from pairs_trading.cointegration import CointResult
from pairs_trading.distance import PairScore, select_pairs_distance


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="B")


def test_dollar_neutral_reverting_spread_is_profitable():
    # Formation: A and B track each other tightly (small noise), so the
    # formation spread std is small. Trading: a clean reverting excursion in A
    # relative to B that pushes the (shared-base) spread well past +/-2 sigma and
    # then reverts through zero. The 2-sigma rule should monetise the reversion.
    n_form = 120
    n_trade = 120
    rng = np.random.default_rng(0)
    base = 100.0
    a_form = base + rng.normal(0, 0.1, n_form)
    b_form = base + rng.normal(0, 0.1, n_form)
    tt = np.arange(n_trade)
    excursion = 3.0 * np.sin(2 * np.pi * tt / 60.0)  # ~3% reverting humps
    a_trade = base + excursion + rng.normal(0, 0.1, n_trade)
    b_trade = base + rng.normal(0, 0.1, n_trade)
    a = np.concatenate([a_form, a_trade])
    b = np.concatenate([b_form, b_trade])

    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))
    pair = PairScore("A", "B", score=0.0)

    result = backtest.run_backtest(
        panel, [pair], formation=n_form, trading=n_trade, entry=2.0, exit=0.0
    )

    assert result.trading == n_trade
    assert result.formation == n_form
    assert len(result.pairs) == 1
    # The spread genuinely breaches the band and reverts, so trades fire.
    assert set(result.pairs[0].positions.unique()) >= {-1, 1}
    # A reverting spread traded on the 2-sigma rule is net positive here.
    assert result.metrics["cumulative_return"] > 0.0
    assert result.equity_curve.iloc[-1] > 1.0


def test_positions_are_in_valid_set():
    n = 200
    rng = np.random.default_rng(3)
    a = 100 + 4 * np.sin(np.arange(n) / 6.0) + rng.normal(0, 0.3, n)
    b = np.full(n, 100.0)
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n))
    res = backtest.run_backtest(panel, [PairScore("A", "B", 0.0)], formation=100)
    pos = res.pairs[0].positions
    assert set(pos.unique()) <= {-1, 0, 1}


def test_distance_return_is_share_based_on_normalised_prices():
    # Distance pairs (beta == 1) use the SHARE-BASED dollar-P&L-over-gross
    # formula on the SAME formation-start-normalised prices the spread is built
    # on (NOT raw prices): pair return ==
    #   lagged_pos * (P1n_prev*r1 - P2n_prev*r2) / (P1n_prev + P2n_prev).
    n_form = 120
    n_trade = 120
    rng = np.random.default_rng(0)
    base = 100.0
    a_form = base + rng.normal(0, 0.1, n_form)
    b_form = base + rng.normal(0, 0.1, n_form)
    tt = np.arange(n_trade)
    a_trade = base + 3.0 * np.sin(2 * np.pi * tt / 60.0) + rng.normal(0, 0.1, n_trade)
    b_trade = base + rng.normal(0, 0.1, n_trade)
    a = np.concatenate([a_form, a_trade])
    b = np.concatenate([b_form, b_trade])
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))

    res = backtest.run_backtest(
        panel, [PairScore("A", "B", 0.0)], formation=n_form, trading=n_trade
    )
    pair = res.pairs[0]
    assert pair.hedge_ratio == 1.0

    # Reproduce the share-based formula on the shared-base normalised legs.
    base1 = float(panel["A"].iloc[:n_form].iloc[0])
    base2 = float(panel["B"].iloc[:n_form].iloc[0])
    trading = panel.iloc[n_form : n_form + n_trade]
    p1n = trading["A"] / base1
    p2n = trading["B"] / base2
    r1 = p1n.pct_change()
    r2 = p2n.pct_change()
    dollar = p1n.shift(1) * r1 - 1.0 * p2n.shift(1) * r2
    gross = p1n.shift(1) + 1.0 * p2n.shift(1)
    expected = (pair.positions.shift(1).fillna(0) * (dollar / gross)).fillna(0.0)
    pd.testing.assert_series_equal(pair.returns, expected, check_names=False)

    # Trades fire on this reverting spread (sanity check the window is active).
    active = pair.positions.shift(1).fillna(0) != 0
    assert active.any()


def test_share_based_pnl_matches_hand_computed_formula_on_toy_panel():
    # A held +1 long-spread position (1 share leg1, beta short leg2) over a tiny
    # known price panel must reproduce the hand-computed dollar-P&L-over-gross
    # value EXACTLY. We hold the position constant by making the spread breach
    # the band on day 1 and never revert (it only widens), with default exit=0.
    beta = 3.0
    # Raw prices chosen so the residual spread A - beta*B starts deeply negative
    # (long-spread entry, pos = +1) and stays negative throughout the trading
    # window, so the position is held flat-to-+1 with no exit.
    p1 = np.array([100.0, 101.0, 99.0, 102.0, 100.0, 103.0])
    p2 = np.array([20.0, 20.0, 20.0, 20.0, 20.0, 20.0])
    # Formation: a tight stationary residual centred near zero so the trading
    # excursion is a clean multi-sigma breach.
    n_form = 40
    rng = np.random.default_rng(11)
    bf = 20.0 + rng.normal(0, 0.01, n_form)
    af = beta * bf + rng.normal(0, 0.05, n_form)
    a = np.concatenate([af, p1])
    b = np.concatenate([bf, p2])
    n_trade = len(p1)
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))

    cr = CointResult("A", "B", hedge_ratio=beta, intercept=0.0,
                     adf_pvalue=0.01, adf_stat=-5.0)
    res = backtest.run_backtest(
        panel, [cr], formation=n_form, trading=n_trade, entry=2.0, exit=0.0
    )
    pair = res.pairs[0]

    # Hand-compute the share-based per-unit return on the raw trading legs.
    pos = pair.positions.to_numpy()
    lagged = np.concatenate([[0.0], pos[:-1]])
    expected = np.zeros(n_trade)
    for t in range(1, n_trade):
        r1 = p1[t] / p1[t - 1] - 1.0
        r2 = p2[t] / p2[t - 1] - 1.0
        dollar = p1[t - 1] * r1 - beta * p2[t - 1] * r2
        gross = p1[t - 1] + abs(beta) * p2[t - 1]
        expected[t] = lagged[t] * dollar / gross
    np.testing.assert_allclose(pair.returns.to_numpy(), expected)
    # The position is actually engaged (not all-flat), so the check is non-trivial.
    assert (lagged != 0).any()


def _coint_synthetic() -> tuple[pd.DataFrame, int, int, float]:
    """Build a beta=2 cointegrated pair whose residual spread mean-reverts.

    Formation: tight stationary residual (small std). Trading: a clean reverting
    excursion that breaches +/-2 sigma. Returns (panel, n_form, n_trade, beta).
    """
    n_form = 120
    n_trade = 120
    rng = np.random.default_rng(3)
    beta_true = 2.0
    b = 50 + np.cumsum(rng.normal(0, 0.5, n_form + n_trade))
    eps_form = rng.normal(0, 0.2, n_form)
    tt = np.arange(n_trade)
    eps_trade = 2.5 * np.sin(2 * np.pi * tt / 60.0) + rng.normal(0, 0.2, n_trade)
    eps = np.concatenate([eps_form, eps_trade])
    a = beta_true * b + eps
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))
    return panel, n_form, n_trade, beta_true


def _run_coint(panel, n_form, n_trade, beta, intercept):
    cr = CointResult(
        "A", "B", hedge_ratio=beta, intercept=intercept,
        adf_pvalue=0.01, adf_stat=-5.0,
    )
    return backtest.run_backtest(
        panel, [cr], formation=n_form, trading=n_trade, entry=2.0, exit=0.0
    )


def test_cointegration_pnl_depends_on_hedge_ratio():
    # The core financial-correctness fix: cointegration P&L must change with the
    # fitted beta, because the short leg is weighted by beta. Equal returns
    # across betas would mean the hedge ratio was ignored (the old bug).
    panel, n_form, n_trade, _ = _coint_synthetic()
    r05 = _run_coint(panel, n_form, n_trade, 0.5, 0.0).pairs[0].returns
    r20 = _run_coint(panel, n_form, n_trade, 2.0, 0.0).pairs[0].returns
    r100 = _run_coint(panel, n_form, n_trade, 10.0, 0.0).pairs[0].returns
    assert not np.allclose(r05, r20)
    assert not np.allclose(r20, r100)
    assert not np.allclose(r05, r100)


def test_cointegration_pnl_depends_on_price_levels():
    # The share-based fix also makes the P&L depend on the price LEVELS, not just
    # beta: two panels with the SAME beta and the SAME percentage returns on both
    # legs, but different price levels, must produce different per-unit returns,
    # because the gross-exposure weights P1/(P1+|beta|P2) shift with the levels.
    # (The old beta-multiplier-of-(r1-r2) formula was level-invariant — the bug.)
    n_form = 120
    n_trade = 120
    beta = 2.0
    rng = np.random.default_rng(5)

    def _panel(p1_0: float, p2_0: float) -> pd.DataFrame:
        # Identical multiplicative return paths on both legs across the two
        # panels (same rng seed), only the starting price LEVELS differ. The
        # cointegrating residual breaches the band so the position is engaged.
        ret1 = rng.normal(0, 0.01, n_form + n_trade)
        ret2 = rng.normal(0, 0.01, n_form + n_trade)
        # Inject a reverting excursion into leg 1 over the trading window so a
        # trade actually fires under the fixed-beta residual spread.
        tt = np.arange(n_trade)
        ret1[n_form:] += 0.02 * np.sin(2 * np.pi * tt / 30.0)
        p1 = p1_0 * np.cumprod(1.0 + ret1)
        p2 = p2_0 * np.cumprod(1.0 + ret2)
        return pd.DataFrame({"A": p1, "B": p2}, index=_index(n_form + n_trade))

    # Same beta, same return paths (rng reset), different absolute price levels.
    rng = np.random.default_rng(5)
    low = _panel(50.0, 50.0)
    rng = np.random.default_rng(5)
    high = _panel(50.0, 500.0)  # leg 2 ten times more expensive

    # Centre each residual on its own formation mean so trades fire identically.
    from pairs_trading.signals import residual_spread

    def _ret(panel: pd.DataFrame) -> pd.Series:
        intercept = float(
            residual_spread(
                panel["A"].iloc[:n_form], panel["B"].iloc[:n_form], beta, 0.0
            ).mean()
        )
        return _run_coint(panel, n_form, n_trade, beta, intercept).pairs[0].returns

    r_low = _ret(low)
    r_high = _ret(high)
    # Same beta, same percentage returns, different LEVELS -> different P&L.
    assert not np.allclose(r_low, r_high)


def test_cointegration_correct_beta_spread_reverts_and_profits():
    # With the true beta (2.0) the residual spread mean-reverts; entering at the
    # extremes and exiting at reversion yields a positive P&L of the expected
    # (positive) sign.
    panel, n_form, n_trade, beta_true = _coint_synthetic()
    from pairs_trading.signals import residual_spread

    form_spread = residual_spread(
        panel["A"].iloc[:n_form], panel["B"].iloc[:n_form], beta_true, 0.0
    )
    intercept = float(form_spread.mean())  # centre the spread on its formation mean
    res = _run_coint(panel, n_form, n_trade, beta_true, intercept)
    pair = res.pairs[0]
    # The spread breaches the band, so trades fire.
    assert set(pair.positions.unique()) >= {-1, 1}
    assert res.metrics["cumulative_return"] > 0.0
    assert res.equity_curve.iloc[-1] > 1.0


def test_cointegration_gross_exposure_is_share_based_on_raw_prices():
    # Per-unit-capital convention on RAW prices: dollar P&L of (long 1 share
    # leg1, short beta shares leg2) divided by gross exposure P1 + |beta|*P2.
    # Verify the realised pair return matches that formula exactly.
    panel, n_form, n_trade, _ = _coint_synthetic()
    beta = 2.0
    from pairs_trading.signals import residual_spread

    intercept = float(
        residual_spread(panel["A"].iloc[:n_form], panel["B"].iloc[:n_form], beta, 0.0).mean()
    )
    res = _run_coint(panel, n_form, n_trade, beta, intercept)
    pair = res.pairs[0]
    assert pair.hedge_ratio == beta

    trading = panel.iloc[n_form : n_form + n_trade]
    p1, p2 = trading["A"], trading["B"]
    r1 = p1.pct_change()
    r2 = p2.pct_change()
    dollar = p1.shift(1) * r1 - beta * p2.shift(1) * r2
    gross = p1.shift(1) + abs(beta) * p2.shift(1)
    expected = (pair.positions.shift(1).fillna(0) * (dollar / gross)).fillna(0.0)
    pd.testing.assert_series_equal(pair.returns, expected, check_names=False)


def test_flat_position_earns_zero():
    # Formation noise defines a non-degenerate std; the trading spread then sits
    # at a constant ~1-sigma offset that never breaches the +/-2 sigma band, so
    # no trades fire and returns are exactly zero.
    n_form = 120
    n_trade = 80
    base = 100.0
    rng = np.random.default_rng(7)
    a_form = base + rng.normal(0, 0.5, n_form)
    b_form = base + rng.normal(0, 0.5, n_form)
    a_trade = np.full(n_trade, base + 0.5)  # constant, within band
    b_trade = np.full(n_trade, base)
    a = np.concatenate([a_form, a_trade])
    b = np.concatenate([b_form, b_trade])
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))
    res = backtest.run_backtest(
        panel, [PairScore("A", "B", 0.0)], formation=n_form, trading=n_trade, entry=2.0
    )
    assert np.allclose(res.pairs[0].positions, 0)
    assert np.isclose(res.metrics["cumulative_return"], 0.0)


def test_universe_chosen_from_formation_only_no_trailing_fabrication():
    # A ticker with FULL formation coverage that goes NaN partway through the
    # trading window must (a) be selectable -- it was eligible at the decision
    # point -- and (b) produce NO fabricated P&L on its post-last-print days
    # (the dead tail is never forward-filled into live quotes). We build a clean
    # reverting excursion in A vs B over the formation+early-trading window, then
    # delist BOTH legs after day `last_live` of the trading window.
    n_form = 120
    n_trade = 120
    last_live = 60  # both legs stop trading after this trading-window day
    rng = np.random.default_rng(0)
    base = 100.0
    a_form = base + rng.normal(0, 0.1, n_form)
    b_form = base + rng.normal(0, 0.1, n_form)
    tt = np.arange(n_trade)
    a_trade = base + 3.0 * np.sin(2 * np.pi * tt / 40.0) + rng.normal(0, 0.1, n_trade)
    b_trade = base + rng.normal(0, 0.1, n_trade)
    a = np.concatenate([a_form, a_trade])
    b = np.concatenate([b_form, b_trade])
    panel = pd.DataFrame({"A": a, "B": b}, index=_index(n_form + n_trade))
    # Delist after `last_live` trading days: trailing NaN, NOT carried forward.
    dead_from = n_form + last_live
    panel.iloc[dead_from:, panel.columns.get_loc("A")] = np.nan
    panel.iloc[dead_from:, panel.columns.get_loc("B")] = np.nan

    res = backtest.run_backtest(
        panel, [PairScore("A", "B", 0.0)], formation=n_form, trading=n_trade,
        entry=2.0, exit=0.0,
    )

    # The pair is formation-eligible (full formation coverage) so it IS selected,
    # even though it dies mid-trading -- the universe came from formation only.
    assert len(res.pairs) == 1
    pair = res.pairs[0]
    returns = pair.returns

    # No P&L is fabricated on or after the FIRST dead day: pct_change of a NaN
    # leg is NaN -> filled with 0, so the dead tail contributes exactly zero,
    # never a return manufactured from a stale carried-forward price.
    dead_tail = returns.iloc[last_live:]  # trading-window-relative index
    assert (dead_tail == 0.0).all()
    # Make the no-fabrication claim non-trivial: the position is still HELD
    # (nonzero) through the dead tail, so a naive trailing forward-fill of the
    # stale last price WOULD have manufactured P&L here. It does not, because the
    # dead tail's prices are NaN rather than carried-forward.
    assert (pair.positions.iloc[last_live:] != 0).any()
    # The live portion did trade (sanity: the check on the tail is non-trivial).
    assert (returns.iloc[:last_live] != 0.0).any()
    assert set(pair.positions.iloc[:last_live].unique()) >= {-1, 1}


def test_ticker_sparse_in_formation_is_not_selected():
    # A ticker that is fine over the trading window but sparse in the FORMATION
    # window is NOT formation-eligible and must be excluded from the universe,
    # even though its trading-window data is perfectly fine. Selection looks at
    # formation coverage only.
    n_form = 120
    n_trade = 120
    rng = np.random.default_rng(1)
    base = 100.0
    # B: dense everywhere (the good leg's partner).
    b = base + rng.normal(0, 0.1, n_form + n_trade)
    # C: SPARSE in formation (only the last 10 formation days present) but dense
    # through trading. Coverage over formation ~ 10/120 < 0.95 -> ineligible.
    c_form = np.full(n_form, np.nan)
    c_form[-10:] = base + rng.normal(0, 0.1, 10)
    c_trade = base + rng.normal(0, 0.1, n_trade)
    c = np.concatenate([c_form, c_trade])
    # A: dense everywhere, the eligible partner so a valid pair survives.
    a = base + 2.0 * np.sin(2 * np.pi * np.arange(n_form + n_trade) / 40.0)
    panel = pd.DataFrame({"A": a, "B": b, "C": c}, index=_index(n_form + n_trade))

    # Supply a pair that uses the formation-sparse C: it must be dropped.
    res = backtest.run_backtest(
        panel,
        [PairScore("A", "B", 0.0), PairScore("B", "C", 0.0)],
        formation=n_form, trading=n_trade,
    )
    traded = {(p.asset1, p.asset2) for p in res.pairs}
    assert ("A", "B") in traded
    assert ("B", "C") not in traded  # C ineligible on formation grounds

    # If EVERY supplied pair touches the ineligible ticker, the backtest raises
    # rather than silently trading a name that was not present at formation.
    with pytest.raises(ValueError):
        backtest.run_backtest(
            panel, [PairScore("B", "C", 0.0)], formation=n_form, trading=n_trade
        )


def test_empty_pairs_raises():
    panel = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, 1.5, 2.0]})
    with pytest.raises(ValueError):
        backtest.run_backtest(panel, [], formation=2)


def test_formation_too_large_raises():
    panel = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1.0, 1.5, 2.0]})
    with pytest.raises(ValueError):
        backtest.run_backtest(panel, [PairScore("A", "B", 0.0)], formation=3)


def _gap_case(gap: slice) -> tuple[pd.DataFrame, pd.DataFrame, PairScore]:
    # B is flat. A enters a short-spread position on trading day 5 and holds it.
    # It then moves during ``gap``, where its prices may be missing.
    n_form, n_trade = 60, 40
    rng = np.random.default_rng(4)
    a = 100 + np.concatenate([rng.normal(0, 0.5, n_form), np.full(n_trade, 0.0)])
    a[n_form + 5 :] = 110.0
    a[n_form + 15 :] = 106.0
    panel = pd.DataFrame(
        {"A": a, "B": 100.0}, index=pd.date_range("2020-01-01", periods=100, freq="B")
    )
    gapped = panel.copy()
    gapped.iloc[gap, 0] = np.nan
    return panel, gapped, PairScore("A", "B", 0.0)


@pytest.mark.parametrize("legs", [("A", "B"), ("B", "A")])
def test_move_across_a_gap_is_earned_when_trading_resumes(legs):
    panel, gapped, _ = _gap_case(slice(70, 80))
    pair = PairScore(*legs, 0.0)
    full = run_backtest(panel, [pair], formation=60).pairs[0]
    gap = run_backtest(gapped, [pair], formation=60).pairs[0]
    # The position is kept through the gap and the 110 -> 106 move is booked on
    # the day trading resumes, so the total equals the run without a gap.
    assert (gap.positions == full.positions).all()
    assert (gap.returns.iloc[10:20] == 0.0).all()
    assert gap.returns.iloc[20] == pytest.approx(4 / 210, rel=0.01)
    assert gap.returns.sum() == pytest.approx(full.returns.sum())


def test_no_position_is_opened_while_a_leg_has_no_price():
    # B drops while A has no price. A stale price of A would signal an entry at
    # once; the trade can only open on the first day A has a price again.
    panel, _, pair = _gap_case(slice(0, 0))
    panel.iloc[60:, 0] = 100.0
    panel.iloc[63:70, 0] = np.nan
    panel.iloc[65:, 1] = 90.0
    positions = run_backtest(panel, [pair], formation=60).pairs[0].positions
    assert (positions.iloc[:10] == 0).all()
    assert positions.iloc[10] == -1


@pytest.mark.parametrize("legs", [("A", "B"), ("B", "A")])
def test_pair_earns_nothing_after_a_leg_stops_trading(legs):
    # A never trades again after day 14; B moves on day 18.
    _, gapped, _ = _gap_case(slice(75, 100))
    gapped.iloc[78:, 1] = 102.0
    result = run_backtest(gapped, [PairScore(*legs, 0.0)], formation=60).pairs[0]
    assert (result.positions.iloc[15:] != 0).all()
    assert (result.returns.iloc[15:] == 0.0).all()


def test_no_one_legged_return_when_the_other_leg_stops_during_a_gap():
    # A has a gap and trades again, but B has stopped by then. Booking B's move
    # without A's would be a one-legged return.
    _, gapped, pair = _gap_case(slice(70, 80))
    gapped.iloc[72:, 1] = 120.0
    gapped.iloc[75:, 1] = np.nan
    result = run_backtest(gapped, [pair], formation=60).pairs[0]
    assert (result.returns.iloc[10:] == 0.0).all()


def test_result_does_not_depend_on_prices_after_the_trading_window():
    # A gap that starts in the window and ends after it must not be valued with
    # knowledge of the later price.
    _, gapped, pair = _gap_case(slice(75, 90))
    gapped.iloc[78:, 1] = 102.0
    long = run_backtest(gapped, [pair], formation=60, trading=20)
    short = run_backtest(gapped.iloc[:80], [pair], formation=60, trading=20)
    pd.testing.assert_series_equal(long.portfolio_returns, short.portfolio_returns)


def test_non_string_ticker_labels_work():
    panel, _, _ = _gap_case(slice(0, 0))
    labelled = panel.set_axis([1, 2], axis=1)
    pairs = select_pairs_distance(labelled, formation=60)
    result = run_backtest(labelled, pairs, formation=60)
    by_hand = run_backtest(labelled, [PairScore(1, 2, 0.0)], formation=60)
    expected = run_backtest(panel, [PairScore("A", "B", 0.0)], formation=60)
    for got in (result, by_hand):
        pd.testing.assert_series_equal(got.portfolio_returns, expected.portfolio_returns)
