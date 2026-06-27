"""Quickstart: select distance pairs on liquid tickers and trade one window.

Fetches a handful of liquid S&P 500 tickers from Yahoo Finance (cached locally),
selects the tightest pairs by SSD over a formation window, trades them out of
sample with the 2-sigma rule, prints headline metrics, and saves two figures:

* a spread / z-score panel for the top pair, and
* the portfolio equity curve.

Run with::

    uv run python examples/01_quickstart.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, no interactive window
import matplotlib.pyplot as plt  # noqa: E402

from pairs_trading import metrics  # noqa: E402
from pairs_trading.backtest import run_backtest  # noqa: E402
from pairs_trading.data import load_prices  # noqa: E402
from pairs_trading.distance import select_pairs_distance  # noqa: E402
from pairs_trading.signals import build_positions, distance_spread  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

TICKERS = (
    "KO", "PEP", "PG", "CL", "WMT", "COST",
    "V", "MA", "JPM", "BAC", "GS", "MS",
    "XOM", "CVX", "AAPL", "MSFT", "GOOGL", "INTC",
    "JNJ", "PFE", "HD", "LOW", "T", "VZ",
    "ABBV", "MRK", "AMD", "CSCO", "TGT", "COP",
)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # load_prices defaults to coverage_filter=False: leak-free hygiene only
    # (interior-gap fill, no full-span coverage filter), so the panel is safe to
    # feed straight into selection and the backtest -- run_backtest picks its
    # universe from the formation window alone, never from future availability.
    data = load_prices(TICKERS, start="2018-01-01", end="2020-12-31")
    prices = data.prices
    print(f"Loaded {data!r}")

    # 12 months formation (~252 trading days), 6 months trading (~126).
    formation = 252
    trading = 126

    pairs = select_pairs_distance(prices, n_top=5, formation=formation)
    print("\nTop distance pairs (lowest SSD over formation window):")
    for p in pairs:
        print(f"  {p.asset1:>5} / {p.asset2:<5}  SSD={p.score:.4f}")

    result = run_backtest(prices, pairs, formation=formation, trading=trading)

    print("\nPortfolio metrics (out-of-sample trading window):")
    for key, value in result.metrics.items():
        print(f"  {key:>22}: {value: .4f}")

    # --- Figure 1: spread + z-score for the top pair -------------------------
    # Use the SAME shared formation-start base the backtest uses (see
    # backtest._pair_spread), so the plotted z-score is in the exact coordinates
    # the traded signal lives in. Without the shared base the trading spread
    # would be rebased to its own start and the fixed formation moments would no
    # longer line up.
    top = pairs[0]
    form_prices = prices.iloc[:formation]
    trade_prices = prices.iloc[formation : formation + trading]
    form_a1 = form_prices[top.asset1]
    form_a2 = form_prices[top.asset2]
    base = (
        float(form_a1.loc[form_a1.first_valid_index()]),
        float(form_a2.loc[form_a2.first_valid_index()]),
    )
    form_spread = distance_spread(form_a1, form_a2, base=base)
    trade_spread = distance_spread(
        trade_prices[top.asset1], trade_prices[top.asset2], base=base
    )
    frame = build_positions(
        trade_spread,
        entry=2.0,
        exit=0.0,
        mean=float(form_spread.mean()),
        std=float(form_spread.std(ddof=1)),
    )

    fig, (ax_spread, ax_z) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax_spread.plot(frame.index, frame["spread"], color="#1f3b73", lw=1.2)
    ax_spread.axhline(form_spread.mean(), color="grey", ls="--", lw=0.8, label="formation mean")
    ax_spread.set_ylabel("spread (normalised price diff)")
    ax_spread.set_title(f"{top.asset1} / {top.asset2} spread and z-score (trading window)")
    ax_spread.legend(loc="upper right", fontsize=8)

    ax_z.plot(frame.index, frame["zscore"], color="#1f3b73", lw=1.2)
    ax_z.axhline(2.0, color="#b3261e", ls="--", lw=0.8, label="+/- entry (2 sigma)")
    ax_z.axhline(-2.0, color="#b3261e", ls="--", lw=0.8)
    ax_z.axhline(0.0, color="grey", ls="-", lw=0.6)
    ax_z.set_ylabel("z-score")
    ax_z.set_xlabel("date")
    ax_z.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    spread_path = OUTPUT_DIR / "spread_zscore.png"
    fig.savefig(spread_path, dpi=130)
    plt.close(fig)

    # --- Figure 2: portfolio equity curve ------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result.equity_curve.index, result.equity_curve, color="#1f3b73", lw=1.5)
    ax.axhline(1.0, color="grey", ls="--", lw=0.8)
    ax.set_title("Distance pairs portfolio — out-of-sample equity curve")
    ax.set_ylabel("equity (start = 1.0)")
    ax.set_xlabel("date")
    sharpe = result.metrics["sharpe_ratio"]
    cum = result.metrics["cumulative_return"]
    ax.text(
        0.02,
        0.95,
        f"cumulative return: {cum:.2%}\nSharpe: {sharpe:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    fig.tight_layout()
    equity_path = OUTPUT_DIR / "equity_curve.png"
    fig.savefig(equity_path, dpi=130)
    plt.close(fig)

    print(f"\nSaved figures:\n  {spread_path}\n  {equity_path}")
    assert metrics.TRADING_DAYS_PER_YEAR == 252  # sanity touch on the metrics module


if __name__ == "__main__":
    main()
