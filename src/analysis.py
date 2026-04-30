"""
analysis.py
-----------
Merges sentiment and stock price data, runs correlation analysis,
and computes key statistics for the report.
"""

import pandas as pd
import numpy as np
from scipy import stats


def merge_data(stock_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge stock price data with daily sentiment scores on Date.
    Uses next-day price change (sentiment today predicts price tomorrow).
    """
    stock_df = stock_df.copy()
    sentiment_df = sentiment_df.copy()

    # Shift price change by -1 to align: sentiment[day] -> price_change[day+1]
    stock_df["Next_Day_Change"] = stock_df["Price_Change_Pct"].shift(-1)
    stock_df.dropna(inplace=True)

    stock_df["Date"] = pd.to_datetime(stock_df["Date"])
    sentiment_df["Date"] = pd.to_datetime(sentiment_df["Date"])

    merged = pd.merge(stock_df, sentiment_df, on="Date", how="inner")
    print(f"[INFO] Merged dataset: {len(merged)} rows matched on date.")
    return merged


def compute_correlation(merged_df: pd.DataFrame) -> dict:
    """
    Compute Pearson correlation between avg_sentiment and Next_Day_Change.
    Returns a dict with r, p_value, and interpretation.
    """
    r, p = stats.pearsonr(merged_df["avg_sentiment"], merged_df["Next_Day_Change"])

    if abs(r) < 0.2:
        strength = "Weak"
    elif abs(r) < 0.5:
        strength = "Moderate"
    else:
        strength = "Strong"

    direction = "Positive" if r > 0 else "Negative"

    result = {
        "pearson_r": round(r, 4),
        "p_value": round(p, 4),
        "significant": p < 0.05,
        "interpretation": f"{strength} {direction} correlation"
    }

    print("\n[RESULTS] Correlation Analysis")
    print(f"  Pearson r     : {result['pearson_r']}")
    print(f"  p-value       : {result['p_value']}")
    print(f"  Significant   : {result['significant']}")
    print(f"  Interpretation: {result['interpretation']}")
    return result


def sentiment_vs_price_stats(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average next-day price change grouped by sentiment label.
    """
    stats_df = (
        merged_df.groupby("dominant_sentiment")["Next_Day_Change"]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    stats_df.columns = ["Sentiment", "Avg_Next_Day_Change_%", "Count", "Std_Dev"]
    stats_df = stats_df.round(3)

    print("\n[RESULTS] Average Next-Day Price Change by Sentiment")
    print(stats_df.to_string(index=False))
    return stats_df
