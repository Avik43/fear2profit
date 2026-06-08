"""
analysis.py
-----------
Core analysis functions — each produces one or more figures and/or a summary table.
All figures are saved to FIGURES_DIR; summary tables to OUTPUTS_DIR.
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
from pathlib import Path

from .data_loader import SENTIMENT_ORDER, SENTIMENT_PALETTE

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _savefig(name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔ Saved: figures/{name}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sentiment Distribution
# ─────────────────────────────────────────────────────────────────────────────
def plot_sentiment_distribution(fg: pd.DataFrame):
    """Bar chart of Fear/Greed classification counts and timeline."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Bitcoin Fear & Greed Index — Overview (2018–2025)", fontsize=14, fontweight="bold")

    # Count bar
    counts = fg["classification"].value_counts().reindex(SENTIMENT_ORDER)
    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]
    axes[0].bar(SENTIMENT_ORDER, counts.values, color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title("Days per Sentiment Class")
    axes[0].set_xlabel("Sentiment")
    axes[0].set_ylabel("Number of Days")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 5, str(v), ha="center", fontsize=9)

    # Timeline (rolling 30-day mean of value)
    fg2 = fg.copy()
    fg2["date"] = pd.to_datetime(fg2["date"])
    fg2 = fg2.sort_values("date")
    rolling = fg2.set_index("date")["value"].rolling("30D").mean()
    axes[1].fill_between(rolling.index, rolling.values, alpha=0.4, color="#1f77b4")
    axes[1].plot(rolling.index, rolling.values, color="#1f77b4", linewidth=1)
    axes[1].axhline(25, color="#d62728", linestyle="--", linewidth=0.8, label="Extreme Fear (25)")
    axes[1].axhline(75, color="#2ca02c", linestyle="--", linewidth=0.8, label="Extreme Greed (75)")
    axes[1].set_title("Rolling 30-Day Fear/Greed Score")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Score (0–100)")
    axes[1].legend(fontsize=8)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    _savefig("01_sentiment_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. PnL vs Sentiment
# ─────────────────────────────────────────────────────────────────────────────
def plot_pnl_vs_sentiment(daily: pd.DataFrame, merged: pd.DataFrame):
    """Mean daily PnL, PnL box plots, and win rate by sentiment class."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Trader PnL vs Market Sentiment", fontsize=14, fontweight="bold")

    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]

    # Mean PnL
    mean_pnl = daily.groupby("sentiment")["total_pnl"].mean().reindex(SENTIMENT_ORDER)
    bars = axes[0].bar(SENTIMENT_ORDER, mean_pnl.values, color=colors, edgecolor="white")
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("Mean Daily Total PnL by Sentiment")
    axes[0].set_ylabel("USD")
    axes[0].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    for bar, val in zip(bars, mean_pnl.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 20,
                     f"${val:,.0f}", ha="center", fontsize=8)

    # Box plot — per-trade PnL
    close_df = merged[merged["is_close"] & merged["Closed PnL"].between(-5000, 5000)].copy()
    close_df["sentiment"] = pd.Categorical(close_df["sentiment"], categories=SENTIMENT_ORDER, ordered=True)
    box_data = [close_df[close_df["sentiment"] == s]["Closed PnL"].dropna().values
                for s in SENTIMENT_ORDER]
    bp = axes[1].boxplot(box_data, patch_artist=True, showfliers=False,
                         medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    axes[1].set_title("PnL Distribution per Trade (–$5k to +$5k)")
    axes[1].set_ylabel("Closed PnL (USD)")
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")

    # Win rate
    win_rate = daily.groupby("sentiment")["win_rate"].mean().reindex(SENTIMENT_ORDER)
    axes[2].bar(SENTIMENT_ORDER, win_rate.values * 100, color=colors, edgecolor="white")
    axes[2].axhline(50, color="black", linewidth=0.8, linestyle="--", label="50% baseline")
    axes[2].set_title("Average Win Rate by Sentiment")
    axes[2].set_ylabel("Win Rate (%)")
    axes[2].set_ylim(0, 100)
    axes[2].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    axes[2].legend(fontsize=8)
    for i, v in enumerate(win_rate.values * 100):
        axes[2].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    _savefig("02_pnl_vs_sentiment.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Volume & Activity
# ─────────────────────────────────────────────────────────────────────────────
def plot_volume_by_sentiment(daily: pd.DataFrame):
    """Trade volume and count by sentiment class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Trading Activity vs Market Sentiment", fontsize=14, fontweight="bold")

    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]

    vol = daily.groupby("sentiment")["total_volume_usd"].mean().reindex(SENTIMENT_ORDER)
    axes[0].bar(SENTIMENT_ORDER, vol.values / 1e6, color=colors, edgecolor="white")
    axes[0].set_title("Mean Daily Volume (USD) by Sentiment")
    axes[0].set_ylabel("Volume (millions USD)")
    axes[0].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    for i, v in enumerate(vol.values / 1e6):
        axes[0].text(i, v * 1.02, f"${v:.1f}M", ha="center", fontsize=8)

    cnt = daily.groupby("sentiment")["trade_count"].mean().reindex(SENTIMENT_ORDER)
    axes[1].bar(SENTIMENT_ORDER, cnt.values, color=colors, edgecolor="white")
    axes[1].set_title("Mean Daily Trade Count by Sentiment")
    axes[1].set_ylabel("Trade Count")
    axes[1].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    for i, v in enumerate(cnt.values):
        axes[1].text(i, v * 1.02, f"{v:.0f}", ha="center", fontsize=8)

    plt.tight_layout()
    _savefig("03_volume_by_sentiment.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Long/Short Ratio
# ─────────────────────────────────────────────────────────────────────────────
def plot_long_short_ratio(daily: pd.DataFrame):
    """Long/short ratio by sentiment class."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Long vs Short Positioning by Market Sentiment", fontsize=14, fontweight="bold")

    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]
    ratio = daily.groupby("sentiment")["long_ratio"].mean().reindex(SENTIMENT_ORDER)

    bars = ax.bar(SENTIMENT_ORDER, ratio.values * 100, color=colors, edgecolor="white")
    ax.axhline(50, color="black", linewidth=1, linestyle="--", label="50/50 balance")
    ax.set_ylabel("% Long Trades")
    ax.set_xlabel("Sentiment")
    ax.set_ylim(0, 100)
    ax.set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    ax.legend()

    for bar, val in zip(bars, ratio.values * 100):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f"{val:.1f}%", ha="center", fontsize=9)

    plt.tight_layout()
    _savefig("04_long_short_ratio.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Leverage Analysis
# ─────────────────────────────────────────────────────────────────────────────
def plot_leverage_by_sentiment(daily: pd.DataFrame):
    """Mean leverage proxy by sentiment class."""
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Inferred Leverage by Market Sentiment", fontsize=14, fontweight="bold")

    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]
    lev = daily.groupby("sentiment")["mean_leverage"].mean().reindex(SENTIMENT_ORDER)

    bars = ax.bar(SENTIMENT_ORDER, lev.values, color=colors, edgecolor="white")
    ax.set_ylabel("Mean Leverage Proxy (Size USD / Start Position)")
    ax.set_xlabel("Sentiment")
    ax.set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")

    for bar, val in zip(bars, lev.values):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.02,
                    f"{val:.1f}x", ha="center", fontsize=9)

    plt.tight_layout()
    _savefig("05_leverage_by_sentiment.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Per-Account Performance Heatmap
# ─────────────────────────────────────────────────────────────────────────────
def plot_account_heatmap(acc_summary: pd.DataFrame):
    """Heatmap: account × sentiment bucket win rate."""
    pivot = acc_summary.pivot_table(
        index="Account", columns="bucket", values="win_rate", aggfunc="mean"
    )
    pivot.index = [f"Acc {i+1}" for i in range(len(pivot))]

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, len(pivot) * 0.4 + 2)))
    fig.suptitle("Per-Account Performance by Sentiment Bucket", fontsize=14, fontweight="bold")

    sns.heatmap(pivot, ax=axes[0], cmap="RdYlGn", vmin=0, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5, cbar_kws={"label": "Win Rate"})
    axes[0].set_title("Win Rate (Fear / Neutral / Greed)")
    axes[0].set_xlabel("Sentiment Bucket")
    axes[0].set_ylabel("Account")

    pnl_pivot = acc_summary.pivot_table(
        index="Account", columns="bucket", values="total_pnl", aggfunc="sum"
    )
    pnl_pivot.index = [f"Acc {i+1}" for i in range(len(pnl_pivot))]
    sns.heatmap(pnl_pivot, ax=axes[1], cmap="RdYlGn",
                annot=True, fmt=".0f", linewidths=0.5, cbar_kws={"label": "Total PnL (USD)"})
    axes[1].set_title("Total PnL (USD) by Sentiment Bucket")
    axes[1].set_xlabel("Sentiment Bucket")
    axes[1].set_ylabel("Account")

    plt.tight_layout()
    _savefig("06_account_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Coin-Level Analysis
# ─────────────────────────────────────────────────────────────────────────────
def plot_coin_sentiment_alpha(coin_summary: pd.DataFrame):
    """Top coins by total PnL per sentiment class."""
    fig, axes = plt.subplots(1, len(SENTIMENT_ORDER), figsize=(20, 6), sharey=False)
    fig.suptitle("Top Coins by PnL in Each Sentiment Regime", fontsize=14, fontweight="bold")

    for ax, sent in zip(axes, SENTIMENT_ORDER):
        sub = coin_summary[coin_summary["sentiment"] == sent].nlargest(10, "total_pnl")
        color = SENTIMENT_PALETTE[sent]
        ax.barh(sub["Coin"], sub["total_pnl"], color=color, edgecolor="white")
        ax.set_title(sent, color=color, fontweight="bold")
        ax.set_xlabel("Total PnL (USD)")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.invert_yaxis()

    plt.tight_layout()
    _savefig("07_coin_sentiment_alpha.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Correlation & Statistical Tests
# ─────────────────────────────────────────────────────────────────────────────
def correlation_and_stats(daily: pd.DataFrame) -> dict:
    """Pearson/Spearman correlations and Mann-Whitney test results."""
    results = {}

    valid = daily[["fg_value", "total_pnl", "win_rate", "trade_count"]].dropna()

    # Pearson
    r_pnl,   p_pnl   = stats.pearsonr(valid["fg_value"], valid["total_pnl"])
    r_win,   p_win   = stats.pearsonr(valid["fg_value"], valid["win_rate"])
    r_vol,   p_vol   = stats.pearsonr(valid["fg_value"], valid["trade_count"])

    # Spearman
    rs_pnl,  ps_pnl  = stats.spearmanr(valid["fg_value"], valid["total_pnl"])

    # Mann-Whitney: Fear vs Greed PnL
    fear_pnl  = daily[daily["sentiment"].isin(["Fear", "Extreme Fear"])]["total_pnl"].dropna()
    greed_pnl = daily[daily["sentiment"].isin(["Greed", "Extreme Greed"])]["total_pnl"].dropna()
    mw_stat, mw_p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")

    results["pearson_fg_vs_pnl"]   = {"r": r_pnl,  "p": p_pnl}
    results["pearson_fg_vs_winrate"] = {"r": r_win, "p": p_win}
    results["pearson_fg_vs_volume"]= {"r": r_vol,  "p": p_vol}
    results["spearman_fg_vs_pnl"]  = {"rho": rs_pnl, "p": ps_pnl}
    results["mannwhitney_fear_vs_greed_pnl"] = {"stat": mw_stat, "p": mw_p}

    # Scatter: FG value vs daily PnL
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Correlation: Fear/Greed Score vs Trader Performance", fontsize=14, fontweight="bold")

    scatter_data = daily.dropna(subset=["fg_value", "total_pnl"])
    sent_colors = scatter_data["sentiment"].map(SENTIMENT_PALETTE).fillna("grey")
    axes[0].scatter(scatter_data["fg_value"], scatter_data["total_pnl"],
                    c=sent_colors, alpha=0.5, s=20)
    # Regression line
    m, b, _, _, _ = stats.linregress(scatter_data["fg_value"], scatter_data["total_pnl"])
    xs = np.linspace(0, 100, 100)
    axes[0].plot(xs, m * xs + b, color="black", linewidth=1.5, label=f"r={r_pnl:.2f}, p={p_pnl:.3f}")
    axes[0].set_xlabel("Fear/Greed Score")
    axes[0].set_ylabel("Total Daily PnL (USD)")
    axes[0].set_title("Fear/Greed Score vs Daily PnL")
    axes[0].legend(fontsize=9)

    scatter_wr = daily.dropna(subset=["fg_value", "win_rate"])
    sc_colors = scatter_wr["sentiment"].map(SENTIMENT_PALETTE).fillna("grey")
    axes[1].scatter(scatter_wr["fg_value"], scatter_wr["win_rate"] * 100,
                    c=sc_colors, alpha=0.5, s=20)
    m2, b2, _, _, _ = stats.linregress(scatter_wr["fg_value"], scatter_wr["win_rate"])
    axes[1].plot(xs, (m2 * xs + b2) * 100, color="black", linewidth=1.5,
                 label=f"r={r_win:.2f}, p={p_win:.3f}")
    axes[1].set_xlabel("Fear/Greed Score")
    axes[1].set_ylabel("Win Rate (%)")
    axes[1].set_title("Fear/Greed Score vs Win Rate")
    axes[1].legend(fontsize=9)

    # Legend for sentiment colours
    from matplotlib.patches import Patch
    handles = [Patch(color=SENTIMENT_PALETTE[s], label=s) for s in SENTIMENT_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.05))

    plt.tight_layout()
    _savefig("08_correlation_scatter.png")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 9. Cumulative PnL Timeline
# ─────────────────────────────────────────────────────────────────────────────
def plot_cumulative_pnl_timeline(daily: pd.DataFrame):
    """Cumulative PnL over time, shaded by sentiment."""
    daily2 = daily.copy()
    daily2["date"] = pd.to_datetime(daily2["date"])
    daily_agg = daily2.groupby("date").agg(
        total_pnl=("total_pnl", "sum"),
        sentiment=("sentiment", "first"),
        fg_value=("fg_value", "first"),
    ).reset_index()
    daily_agg = daily_agg.sort_values("date")
    daily_agg["cumulative_pnl"] = daily_agg["total_pnl"].cumsum()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    fig.suptitle("Cumulative PnL & Fear/Greed Timeline", fontsize=14, fontweight="bold")

    # Shade background by sentiment
    for sent in SENTIMENT_ORDER:
        mask = daily_agg["sentiment"] == sent
        dates = daily_agg[mask]["date"]
        if dates.empty:
            continue
        for d in dates:
            ax1.axvspan(d, d + pd.Timedelta(days=1),
                        color=SENTIMENT_PALETTE[sent], alpha=0.15, linewidth=0)

    ax1.plot(daily_agg["date"], daily_agg["cumulative_pnl"],
             color="black", linewidth=1.5, label="Cumulative PnL")
    ax1.set_ylabel("Cumulative PnL (USD)")
    ax1.set_title("Cumulative Closed PnL Over Time")
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1e6:.1f}M" if abs(x) >= 1e6 else f"${x:,.0f}")
    )

    # Fear/Greed score
    ax2.fill_between(daily_agg["date"], daily_agg["fg_value"], alpha=0.5,
                     color="#1f77b4", label="F&G Score")
    ax2.plot(daily_agg["date"], daily_agg["fg_value"], color="#1f77b4", linewidth=0.8)
    ax2.axhline(25, color="#d62728", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.axhline(75, color="#2ca02c", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_ylabel("Fear/Greed Score")
    ax2.set_xlabel("Date")
    ax2.set_ylim(0, 100)

    # Shared legend
    from matplotlib.patches import Patch
    legend_handles = [Patch(color=SENTIMENT_PALETTE[s], label=s, alpha=0.5) for s in SENTIMENT_ORDER]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    _savefig("09_cumulative_pnl_timeline.png")


# ─────────────────────────────────────────────────────────────────────────────
# 10. Risk-Adjusted Returns (Sharpe proxy)
# ─────────────────────────────────────────────────────────────────────────────
def plot_risk_adjusted_returns(daily: pd.DataFrame):
    """Sharpe-like ratio (mean/std of daily PnL) per sentiment class."""
    sharpe = (
        daily.groupby("sentiment")["total_pnl"]
        .agg(["mean", "std"])
        .reindex(SENTIMENT_ORDER)
    )
    sharpe["sharpe"] = sharpe["mean"] / (sharpe["std"] + 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk-Adjusted Returns by Sentiment", fontsize=14, fontweight="bold")

    colors = [SENTIMENT_PALETTE[c] for c in SENTIMENT_ORDER]

    axes[0].bar(SENTIMENT_ORDER, sharpe["mean"].values, color=colors, edgecolor="white", label="Mean PnL")
    axes[0].set_title("Mean Daily PnL")
    axes[0].set_ylabel("USD")
    axes[0].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")

    axes[1].bar(SENTIMENT_ORDER, sharpe["sharpe"].values, color=colors, edgecolor="white")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Sharpe-like Ratio (Mean / Std PnL)")
    axes[1].set_ylabel("Ratio")
    axes[1].set_xticklabels(SENTIMENT_ORDER, rotation=20, ha="right")
    for i, v in enumerate(sharpe["sharpe"].values):
        axes[1].text(i, v * 1.05 if v > 0 else v - 0.01, f"{v:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    _savefig("10_risk_adjusted_returns.png")
    return sharpe


# ─────────────────────────────────────────────────────────────────────────────
# Save Summary Tables
# ─────────────────────────────────────────────────────────────────────────────
def save_summary_tables(daily, acc_summary, coin_summary, stat_results, sharpe):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Daily sentiment summary
    sent_summary = (
        daily.groupby("sentiment")
        .agg(
            days          = ("date", "count"),
            total_pnl     = ("total_pnl", "sum"),
            mean_daily_pnl= ("total_pnl", "mean"),
            avg_win_rate  = ("win_rate", "mean"),
            avg_volume_usd= ("total_volume_usd", "mean"),
            avg_trade_cnt = ("trade_count", "mean"),
            avg_long_ratio= ("long_ratio", "mean"),
        )
        .reindex(SENTIMENT_ORDER)
        .reset_index()
    )
    sent_summary.to_csv(OUTPUTS_DIR / "sentiment_summary.csv", index=False)
    print("  ✔ Saved: outputs/sentiment_summary.csv")

    acc_summary.to_csv(OUTPUTS_DIR / "account_sentiment_summary.csv", index=False)
    print("  ✔ Saved: outputs/account_sentiment_summary.csv")

    coin_summary.to_csv(OUTPUTS_DIR / "coin_sentiment_summary.csv", index=False)
    print("  ✔ Saved: outputs/coin_sentiment_summary.csv")

    sharpe.to_csv(OUTPUTS_DIR / "risk_adjusted_returns.csv")
    print("  ✔ Saved: outputs/risk_adjusted_returns.csv")

    # Key findings text
    lines = ["=" * 60, "KEY FINDINGS — Bitcoin Sentiment × Trader Performance", "=" * 60, ""]

    best_pnl = sent_summary.loc[sent_summary["mean_daily_pnl"].idxmax(), "sentiment"]
    best_wr  = sent_summary.loc[sent_summary["avg_win_rate"].idxmax(), "sentiment"]
    best_vol = sent_summary.loc[sent_summary["avg_volume_usd"].idxmax(), "sentiment"]

    lines += [
        f"1. Highest mean daily PnL regime : {best_pnl}",
        f"2. Highest average win rate regime : {best_wr}",
        f"3. Highest trading volume regime  : {best_vol}",
        "",
        "Correlation (Fear/Greed score vs daily PnL):",
        f"  Pearson  r = {stat_results['pearson_fg_vs_pnl']['r']:.3f}  "
        f"(p = {stat_results['pearson_fg_vs_pnl']['p']:.4f})",
        f"  Spearman ρ = {stat_results['spearman_fg_vs_pnl']['rho']:.3f}  "
        f"(p = {stat_results['spearman_fg_vs_pnl']['p']:.4f})",
        "",
        "Mann-Whitney U (Fear vs Greed PnL distributions):",
        f"  statistic = {stat_results['mannwhitney_fear_vs_greed_pnl']['stat']:.0f}  "
        f"p = {stat_results['mannwhitney_fear_vs_greed_pnl']['p']:.4f}",
        "",
        "Sharpe-like Ratios by Sentiment:",
    ]
    for idx, row in sharpe.iterrows():
        lines.append(f"  {idx:15s}: {row['sharpe']:.3f}")

    lines += ["", "=" * 60]

    with open(OUTPUTS_DIR / "key_findings.txt", "w") as f:
        f.write("\n".join(lines))
    print("  ✔ Saved: outputs/key_findings.txt")
    print()
    print("\n".join(lines))
