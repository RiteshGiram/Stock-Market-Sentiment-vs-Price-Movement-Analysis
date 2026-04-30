"""
main.py
-------
Stock Market Sentiment vs Price Movement
Full pipeline: fetch data → sentiment → correlation → visualize
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fetch_data import fetch_stock_prices, fetch_news_headlines
from sentiment import score_headlines, aggregate_daily_sentiment
from analysis import merge_data, compute_correlation, sentiment_vs_price_stats
from visualize import (
    plot_sentiment_over_time,
    plot_price_and_sentiment,
    plot_correlation_scatter,
    plot_sentiment_price_change_bar
)


def main():
    print("=" * 55)
    print("  Stock Market Sentiment vs Price Movement Analysis")
    print("=" * 55)

    # ── Step 1: Fetch Data ─────────────────────────────────
    print("\n[STEP 1] Fetching data...")
    stock_df = fetch_stock_prices(days=30)
    news_df = fetch_news_headlines(days=30)

    # ── Step 2: Sentiment Analysis ─────────────────────────
    print("\n[STEP 2] Running sentiment analysis...")
    scored_df = score_headlines(news_df)
    daily_sentiment = aggregate_daily_sentiment(scored_df)

    # ── Step 3: Merge & Correlate ──────────────────────────
    print("\n[STEP 3] Merging and analyzing correlation...")
    merged_df = merge_data(stock_df, daily_sentiment)

    if len(merged_df) < 5:
        print("[ERROR] Not enough overlapping dates. Check your data sources.")
        return

    corr = compute_correlation(merged_df)
    stats_df = sentiment_vs_price_stats(merged_df)

    # ── Step 4: Visualize ──────────────────────────────────
    print("\n[STEP 4] Generating charts...")
    plot_sentiment_over_time(daily_sentiment)
    plot_price_and_sentiment(merged_df)
    plot_correlation_scatter(merged_df, corr["pearson_r"])
    plot_sentiment_price_change_bar(stats_df)

    # ── Summary ────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  ANALYSIS COMPLETE")
    print("=" * 55)
    print(f"  Pearson r     : {corr['pearson_r']}")
    print(f"  p-value       : {corr['p_value']}")
    print(f"  Significant   : {corr['significant']}")
    print(f"  Correlation   : {corr['interpretation']}")
    print(f"\n  Charts saved in: ./outputs/")
    print("=" * 55)


if __name__ == "__main__":
    main()
