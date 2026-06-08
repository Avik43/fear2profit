"""
feature_engineering.py
-----------------------
Derives daily aggregates and enriched features used by analysis.py.
"""

import pandas as pd
import numpy as np
from .data_loader import SENTIMENT_ORDER


def daily_trader_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate per-day trader metrics.

    Returns one row per (date, sentiment) with:
      - total_pnl, mean_pnl, median_pnl
      - trade_count, close_count
      - win_rate  (% of close trades with PnL > 0)
      - total_volume_usd
      - mean_leverage_proxy
      - long_count, short_count, long_ratio
    """
    close_df = merged[merged["is_close"]].copy()

    daily = (
        close_df.groupby(["date", "sentiment", "fg_value"])
        .agg(
            total_pnl       = ("Closed PnL", "sum"),
            mean_pnl        = ("Closed PnL", "mean"),
            median_pnl      = ("Closed PnL", "median"),
            close_count     = ("Closed PnL", "count"),
            win_count       = ("is_profitable", "sum"),
        )
        .reset_index()
    )
    daily["win_rate"] = daily["win_count"] / daily["close_count"]

    # Volume over ALL trades that day
    vol_daily = (
        merged.groupby("date")
        .agg(
            trade_count      = ("Size USD", "count"),
            total_volume_usd = ("Size USD", "sum"),
        )
        .reset_index()
    )

    # Leverage proxy
    lev_daily = (
        merged[merged["leverage_proxy"].notna()]
        .groupby("date")["leverage_proxy"]
        .mean()
        .reset_index()
        .rename(columns={"leverage_proxy": "mean_leverage"})
    )

    # Long/Short ratio
    dir_daily = (
        merged.groupby("date")
        .agg(
            long_count  = ("is_long", "sum"),
            short_count = ("is_short", "sum"),
        )
        .reset_index()
    )
    dir_daily["long_ratio"] = dir_daily["long_count"] / (
        dir_daily["long_count"] + dir_daily["short_count"] + 1e-9
    )

    daily = (
        daily
        .merge(vol_daily, on="date", how="left")
        .merge(lev_daily,  on="date", how="left")
        .merge(dir_daily,  on="date", how="left")
    )

    daily["sentiment"] = pd.Categorical(
        daily["sentiment"], categories=SENTIMENT_ORDER, ordered=True
    )
    daily = daily.sort_values("date").reset_index(drop=True)
    return daily


def per_account_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-account metrics split by sentiment bucket (Fear vs Greed)."""
    close_df = merged[merged["is_close"]].copy()

    # Bucket into Fear / Neutral / Greed
    close_df["bucket"] = close_df["sentiment"].map(
        lambda x: "Fear" if x in ("Extreme Fear", "Fear")
        else ("Greed" if x in ("Greed", "Extreme Greed") else "Neutral")
    )

    acc = (
        close_df.groupby(["Account", "bucket"])
        .agg(
            total_pnl  = ("Closed PnL", "sum"),
            trade_count= ("Closed PnL", "count"),
            win_count  = ("is_profitable", "sum"),
        )
        .reset_index()
    )
    acc["win_rate"] = acc["win_count"] / acc["trade_count"]
    return acc


def coin_sentiment_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """PnL by coin × sentiment class (top coins only)."""
    close_df = merged[merged["is_close"]].copy()

    top_coins = (
        close_df.groupby("Coin")["Closed PnL"]
        .sum()
        .abs()
        .nlargest(20)
        .index.tolist()
    )
    close_df = close_df[close_df["Coin"].isin(top_coins)]

    coin_sent = (
        close_df.groupby(["Coin", "sentiment"])
        .agg(
            total_pnl   = ("Closed PnL", "sum"),
            trade_count = ("Closed PnL", "count"),
            win_rate    = ("is_profitable", "mean"),
        )
        .reset_index()
    )
    return coin_sent
