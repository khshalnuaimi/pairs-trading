"""Study: distance vs cointegration selection over rolling formation/trading windows.

Runs both pair-selection families on the same liquid S&P 500 sample and compares
their out-of-sample performance across several non-overlapping 12-month
formation / 6-month trading windows. Saves:

* an equity-curve comparison (distance vs cointegration, concatenated across
  windows), and
* a bar chart of per-window Sharpe ratios.

This is illustrative, not a production strategy: no transaction costs, no
financing, no slippage, equal weighting, and a small fixed universe.

Run with::

    uv run python examples/02_study.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pairs_trading import metrics  # noqa: E402
from pairs_trading.backtest import run_backtest  # noqa: E402
from pairs_trading.cointegration import engle_granger_pairs  # noqa: E402
from pairs_trading.data import DEFAULT_TICKERS, load_prices  # noqa: E402
from pairs_trading.distance import select_pairs_distance  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

FORMATION = 252  # ~12 months
TRADING = 126  # ~6 months
N_TOP = 10
PVALUE = 0.05


def _windows(n_rows: int, formation: int, trading: int) -> list[tuple[int, int]]:
    """Non-overlapping (formation_start, trading_end) windows covering the panel."""
    step = formation + trading
    starts = range(0, n_rows - step + 1, step)
    return [(s, s + step) for s in starts]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # load_prices defaults to coverage_filter=False: leak-free hygiene only (no
    # full-span coverage filter), so feeding the panel into select_* and
    # run_backtest introduces no future-availability look-ahead -- the backtest
    # selects its tradeable universe from each formation window alone.
    data = load_prices(DEFAULT_TICKERS, start="2017-01-01", end="2022-12-31")
    prices = data.prices
    print(f"Loaded {data!r}")

    windows = _windows(len(prices), FORMATION, TRADING)
    print(f"\n{len(windows)} non-overlapping windows "
          f"({FORMATION}d formation / {TRADING}d trading).")

    dist_returns: list[pd.Series] = []
    coint_returns: list[pd.Series] = []
    rows = []

    for k, (start, end) in enumerate(windows, start=1):
        block = prices.iloc[start:end]

        dist_pairs = select_pairs_distance(block, n_top=N_TOP, formation=FORMATION)
        coint_pairs = engle_granger_pairs(block, pvalue_threshold=PVALUE, formation=FORMATION)

        dist_res = run_backtest(block, dist_pairs, formation=FORMATION, trading=TRADING)
        dist_returns.append(dist_res.portfolio_returns)

        if coint_pairs:
            coint_res = run_backtest(
                block, coint_pairs, formation=FORMATION, trading=TRADING
            )
            coint_returns.append(coint_res.portfolio_returns)
            coint_sharpe = coint_res.metrics["sharpe_ratio"]
            coint_cum = coint_res.metrics["cumulative_return"]
            n_coint = len(coint_pairs)
        else:
            coint_sharpe = float("nan")
            coint_cum = float("nan")
            n_coint = 0

        rows.append(
            {
                "window": k,
                "n_distance_pairs": len(dist_pairs),
                "n_coint_pairs": n_coint,
                "distance_sharpe": dist_res.metrics["sharpe_ratio"],
                "distance_cum_return": dist_res.metrics["cumulative_return"],
                "coint_sharpe": coint_sharpe,
                "coint_cum_return": coint_cum,
            }
        )
        print(
            f"  window {k}: distance pairs={len(dist_pairs)} "
            f"Sharpe={dist_res.metrics['sharpe_ratio']:.2f} | "
            f"coint pairs={n_coint} Sharpe={coint_sharpe:.2f}"
        )

    summary = pd.DataFrame(rows).set_index("window")
    print("\nPer-window summary:")
    print(summary.to_string(float_format=lambda v: f"{v: .3f}"))

    # --- Figure 1: concatenated equity curves --------------------------------
    dist_all = pd.concat(dist_returns)
    dist_curve = metrics.equity_curve(dist_all)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        range(len(dist_curve)),
        dist_curve.to_numpy(),
        label="distance",
        color="#1f3b73",
        lw=1.5,
    )
    if coint_returns:
        coint_all = pd.concat(coint_returns)
        coint_curve = metrics.equity_curve(coint_all)
        ax.plot(
            range(len(coint_curve)),
            coint_curve.to_numpy(),
            label="cointegration",
            color="#b3261e",
            lw=1.5,
        )
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_title("Distance vs cointegration — concatenated out-of-sample equity")
    ax.set_xlabel("trading day (windows concatenated)")
    ax.set_ylabel("equity (start = 1.0)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    equity_path = OUTPUT_DIR / "study_equity_comparison.png"
    fig.savefig(equity_path, dpi=130)
    plt.close(fig)

    # --- Figure 2: per-window Sharpe bars ------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.4
    idx = summary.index.to_numpy()
    ax.bar(idx - width / 2, summary["distance_sharpe"], width, label="distance", color="#1f3b73")
    ax.bar(idx + width / 2, summary["coint_sharpe"], width, label="cointegration", color="#b3261e")
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set_title("Out-of-sample Sharpe by window")
    ax.set_xlabel("window")
    ax.set_ylabel("annualized Sharpe")
    ax.set_xticks(idx)
    ax.legend(fontsize=9)
    fig.tight_layout()
    sharpe_path = OUTPUT_DIR / "study_sharpe_by_window.png"
    fig.savefig(sharpe_path, dpi=130)
    plt.close(fig)

    print(f"\nSaved figures:\n  {equity_path}\n  {sharpe_path}")


if __name__ == "__main__":
    main()
