"""
main_analysis.py
----------------
Entry point — runs the full analysis pipeline end-to-end.

Usage:
    python main_analysis.py

All figures saved to ./figures/
All summary tables saved to ./outputs/
"""

import sys
from pathlib import Path

# Allow running from any directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # headless rendering

from src.data_loader import load_all
from src.feature_engineering import (
    daily_trader_summary,
    per_account_summary,
    coin_sentiment_summary,
)
from src.analysis import (
    plot_sentiment_distribution,
    plot_pnl_vs_sentiment,
    plot_volume_by_sentiment,
    plot_long_short_ratio,
    plot_leverage_by_sentiment,
    plot_account_heatmap,
    plot_coin_sentiment_alpha,
    correlation_and_stats,
    plot_cumulative_pnl_timeline,
    plot_risk_adjusted_returns,
    save_summary_tables,
)


def main():
    print("=" * 60)
    print("  Bitcoin Sentiment × Trader Performance Analysis")
    print("=" * 60)

    # ── 1. Load data ──────────────────────────────────────────────
    print("\n[1/4] Loading & merging data...")
    fg, td, merged = load_all()
    print(f"  Fear/Greed rows  : {len(fg):,}")
    print(f"  Trader rows      : {len(td):,}")
    print(f"  Merged rows      : {len(merged):,}")
    print(f"  Sentiment overlap: {merged['sentiment'].notna().sum():,} rows matched")

    # ── 2. Feature engineering ─────────────────────────────────────
    print("\n[2/4] Engineering features...")
    daily      = daily_trader_summary(merged)
    acc_summ   = per_account_summary(merged)
    coin_summ  = coin_sentiment_summary(merged)
    print(f"  Daily summaries  : {len(daily):,} rows")
    print(f"  Account summaries: {len(acc_summ):,} rows")
    print(f"  Coin summaries   : {len(coin_summ):,} rows")

    # ── 3. Plots ──────────────────────────────────────────────────
    print("\n[3/4] Generating figures...")
    plot_sentiment_distribution(fg)
    plot_pnl_vs_sentiment(daily, merged)
    plot_volume_by_sentiment(daily)
    plot_long_short_ratio(daily)
    plot_leverage_by_sentiment(daily)
    plot_account_heatmap(acc_summ)
    plot_coin_sentiment_alpha(coin_summ)
    stat_results = correlation_and_stats(daily)
    plot_cumulative_pnl_timeline(daily)
    sharpe = plot_risk_adjusted_returns(daily)

    # ── 4. Save outputs ───────────────────────────────────────────
    print("\n[4/4] Saving summary tables & key findings...")
    save_summary_tables(daily, acc_summ, coin_summ, stat_results, sharpe)

    print("\n✅  Analysis complete!")
    print("   Figures  → ./figures/")
    print("   Outputs  → ./outputs/")


if __name__ == "__main__":
    main()
