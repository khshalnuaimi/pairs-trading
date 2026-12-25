import numpy as np
import pandas as pd

from pairs_trading import distance


def _panel_from_series(**series: np.ndarray) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=len(next(iter(series.values()))), freq="B")
    return pd.DataFrame({k: v for k, v in series.items()}, index=idx)


def test_normalize_starts_at_one():
    panel = _panel_from_series(
        A=np.array([10.0, 11.0, 12.0]),
        B=np.array([100.0, 90.0, 95.0]),
    )
    norm = distance.normalize_prices(panel)
    assert np.isclose(norm.iloc[0, 0], 1.0)
    assert np.isclose(norm.iloc[0, 1], 1.0)
    # Relative moves preserved.
    assert np.isclose(norm["A"].iloc[1], 1.1)
    assert np.isclose(norm["B"].iloc[2], 0.95)


def test_ssd_identical_normalized_series_is_zero():
    # Two series that differ only by a constant scale normalise identically,
    # so their SSD must be zero.
    base = np.linspace(50, 80, 60)
    panel = _panel_from_series(A=base, B=base * 3.0)
    ssd = distance.ssd_matrix(panel)
    assert np.isclose(ssd.loc["A", "B"], 0.0, atol=1e-12)
    # Diagonal is zero.
    assert ssd.loc["A", "A"] == 0.0


def test_ssd_divergent_series_is_large():
    n = 60
    rising = np.linspace(1.0, 2.0, n)
    falling = np.linspace(1.0, 0.5, n)
    panel = _panel_from_series(UP=rising, DOWN=falling)
    ssd = distance.ssd_matrix(panel)
    assert ssd.loc["UP", "DOWN"] > 1.0


def test_select_top_n_picks_closest_pair():
    rng = np.random.default_rng(7)
    n = 120
    walk = np.cumsum(rng.normal(0, 1, n)) + 100
    # close pair: walk + tiny noise; far pair: an unrelated trend
    panel = _panel_from_series(
        X=walk,
        X_TWIN=walk + rng.normal(0, 0.01, n),
        TREND=np.linspace(100, 200, n),
    )
    pairs = distance.select_pairs_distance(panel, n_top=1)
    assert len(pairs) == 1
    chosen = {pairs[0].asset1, pairs[0].asset2}
    assert chosen == {"X", "X_TWIN"}
    assert pairs[0].method == "distance"


def test_select_orders_by_ascending_ssd():
    rng = np.random.default_rng(11)
    n = 80
    base = np.cumsum(rng.normal(0, 1, n)) + 50
    panel = _panel_from_series(
        A=base,
        B=base + rng.normal(0, 0.02, n),  # very close to A
        C=base + rng.normal(0, 0.5, n),  # looser
        D=np.linspace(50, 10, n),  # diverging
    )
    pairs = distance.select_pairs_distance(panel, n_top=10)
    scores = [p.score for p in pairs]
    assert scores == sorted(scores)
    # closest pair should be A-B
    assert {pairs[0].asset1, pairs[0].asset2} == {"A", "B"}


def test_formation_window_truncates():
    n = 100
    panel = _panel_from_series(
        A=np.linspace(1, 2, n),
        B=np.linspace(1, 3, n),
    )
    # Over a short early window the two are still close; SSD should grow with
    # a longer formation window.
    short = distance.select_pairs_distance(panel, n_top=1, formation=10)[0].score
    long = distance.select_pairs_distance(panel, n_top=1, formation=100)[0].score
    assert long > short


def test_non_overlapping_pair_scores_inf_not_zero():
    # B is never observed on the same dates as A (disjoint NaN masks). A naive
    # nansum would score this pair 0 (the tightest!). It must be +inf instead.
    n = 20
    a = np.concatenate([np.linspace(10, 12, 10), np.full(10, np.nan)])
    b = np.concatenate([np.full(10, np.nan), np.linspace(10, 12, 10)])
    # A close, fully-overlapping reference pair so something valid remains.
    c = np.linspace(10, 12, n)
    d = c + 0.001
    panel = _panel_from_series(A=a, B=b, C=c, D=d)
    ssd = distance.ssd_matrix(panel, min_overlap=2)
    assert not np.isfinite(ssd.loc["A", "B"])
    assert np.isfinite(ssd.loc["C", "D"])


def test_select_excludes_insufficient_overlap_pairs():
    n = 20
    a = np.concatenate([np.linspace(10, 12, 10), np.full(10, np.nan)])
    b = np.concatenate([np.full(10, np.nan), np.linspace(10, 12, 10)])
    c = np.linspace(10, 12, n)
    d = c + 0.001
    panel = _panel_from_series(A=a, B=b, C=c, D=d)
    pairs = distance.select_pairs_distance(panel, n_top=10, min_overlap=2)
    selected = {frozenset((p.asset1, p.asset2)) for p in pairs}
    # The disjoint A-B pair is excluded; the overlapping C-D pair is kept.
    assert frozenset(("A", "B")) not in selected
    assert frozenset(("C", "D")) in selected
    # No returned pair carries an infinite score.
    assert all(np.isfinite(p.score) for p in pairs)


def test_zero_base_column_is_dropped_not_scored_zero():
    # A column whose only "prices" are zero has no positive base. The docstring
    # promised a "first valid non-zero" base; the column must be dropped, not
    # normalised to an all-NaN/zero series that scores 0 SSD against everything.
    n = 30
    good1 = np.linspace(50, 60, n)
    good2 = good1 + 0.01
    zeros = np.zeros(n)
    panel = _panel_from_series(G1=good1, G2=good2, ZERO=zeros)
    ssd = distance.ssd_matrix(panel)
    assert "ZERO" not in ssd.columns  # dropped for lacking a positive base
    assert {"G1", "G2"} <= set(ssd.columns)
    pairs = distance.select_pairs_distance(panel, n_top=5)
    assert all("ZERO" not in (p.asset1, p.asset2) for p in pairs)


def test_short_history_ticker_is_not_selected():
    # IPO has only 5 formation observations, so its SSD sums over 5 dates and
    # would come out smaller than that of the fully observed pairs.
    rng = np.random.default_rng(0)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (378, 6)), axis=0))
    panel = _panel_from_series(**dict(zip(["A", "B", "C", "D", "E", "IPO"], walks.T)))
    panel.iloc[:247, 5] = np.nan
    pairs = distance.select_pairs_distance(panel, n_top=5, formation=252)
    assert len(pairs) == 5
    assert all("IPO" not in (p.asset1, p.asset2) for p in pairs)


def test_default_coverage_rule_keeps_fully_covered_panel_unchanged():
    # With no missing prices, the selection is exactly the ranking of the full
    # SSD matrix.
    rng = np.random.default_rng(1)
    walks = 100 * np.exp(np.cumsum(rng.normal(0, 0.015, (252, 6)), axis=0))
    panel = _panel_from_series(**dict(zip("ABCDEF", walks.T)))
    ssd = distance.ssd_matrix(panel)
    cols = list(ssd.columns)
    expected = sorted(
        (float(ssd.loc[a, b]), a, b) for i, a in enumerate(cols) for b in cols[i + 1 :]
    )
    pairs = distance.select_pairs_distance(panel, n_top=100)
    assert [(p.score, p.asset1, p.asset2) for p in pairs] == expected
