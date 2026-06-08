"""
data_loader.py
--------------
Loads, cleans, and merges the Fear & Greed Index with Hyperliquid trader data.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SENTIMENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
SENTIMENT_PALETTE = {
    "Extreme Fear": "#d62728",
    "Fear":         "#ff7f0e",
    "Neutral":      "#bcbd22",
    "Greed":        "#2ca02c",
    "Extreme Greed":"#1f77b4",
}


def load_fear_greed(path: str | Path | None = None) -> pd.DataFrame:
    """Load and clean the Fear & Greed Index CSV."""
    path = path or DATA_DIR / "fear_greed_index.csv"
    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["classification"] = df["classification"].str.strip()

    # Ordinal encoding for sentiment
    df["sentiment_score"] = df["classification"].map(
        {c: i for i, c in enumerate(SENTIMENT_ORDER)}
    )
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_trader_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load and clean the Hyperliquid historical trader CSV."""
    path = path or DATA_DIR / "historical_data.csv"
    df = pd.read_csv(path)

    df.columns = df.columns.str.strip()

    # Parse date
    df["datetime"] = pd.to_datetime(df["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce")
    df["date"] = df["datetime"].dt.date

    # Clean numeric columns
    for col in ["Closed PnL", "Size USD", "Size Tokens", "Execution Price", "Start Position", "Fee"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive useful flags
    df["is_close"] = df["Direction"].str.startswith("Close")
    df["is_long"]  = df["Direction"].str.contains("Long", na=False)
    df["is_short"] = df["Direction"].str.contains("Short", na=False)
    df["is_profitable"] = df["Closed PnL"] > 0

    # Net PnL (after fees) — only meaningful on close rows
    df["net_pnl"] = df["Closed PnL"] - df["Fee"].fillna(0)

    # Infer leverage proxy: Size USD / abs(Start Position) where Start Position != 0
    df["leverage_proxy"] = np.where(
        df["Start Position"].abs() > 0,
        df["Size USD"] / df["Start Position"].abs(),
        np.nan,
    )

    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def merge_sentiment(trader_df: pd.DataFrame, fg_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join trader data with daily sentiment classification."""
    fg_lookup = fg_df[["date", "value", "classification", "sentiment_score"]].copy()
    fg_lookup.columns = ["date", "fg_value", "sentiment", "sentiment_score"]

    merged = trader_df.merge(fg_lookup, on="date", how="left")
    return merged


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience loader — returns (fear_greed, trader, merged)."""
    fg = load_fear_greed()
    td = load_trader_data()
    merged = merge_sentiment(td, fg)
    return fg, td, merged
