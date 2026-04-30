"""
visualize.py
------------
Generates all charts for the stock sentiment analysis project.
Saves outputs to the /outputs folder.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

COLORS = {
    "Positive": "#2ecc71",
    "Neutral":  "#f39c12",
    "Negative": "#e74c3c",
    "price":    "#2980b9",
    "sentiment":"#8e44ad"
}


def plot_sentiment_over_time(daily_sentiment: pd.DataFrame):
    """Bar chart of daily average sentiment score over time."""
    fig, ax = plt.subplots(figsize=(14, 5))

    colors = daily_sentiment["dominant_sentiment"].map(COLORS)
    ax.bar(daily_sentiment["Date"], daily_sentiment["avg_sentiment"],
           color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

    ax.set_title("Daily News Sentiment Score Over Time", fontsize=15, fontweight="bold", pad=15)
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Average VADER Compound Score", fontsize=12)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=45, ha="right")

    from matplotlib.patches import Patch
    legend = [Patch(color=COLORS["Positive"], label="Positive"),
              Patch(color=COLORS["Neutral"],  label="Neutral"),
              Patch(color=COLORS["Negative"], label="Negative")]
    ax.legend(handles=legend, loc="upper right")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "1_sentiment_over_time.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


def plot_price_and_sentiment(merged_df: pd.DataFrame):
    """Dual-axis chart: stock price (left) + sentiment score (right)."""
    fig, ax1 = plt.subplots(figsize=(14, 6))

    ax1.plot(merged_df["Date"], merged_df["Close"],
             color=COLORS["price"], linewidth=2.0, label="Close Price")
    ax1.fill_between(merged_df["Date"], merged_df["Close"],
                     alpha=0.1, color=COLORS["price"])
    ax1.set_xlabel("Date", fontsize=12)
    ax1.set_ylabel("Stock Close Price (₹)", color=COLORS["price"], fontsize=12)
    ax1.tick_params(axis="y", labelcolor=COLORS["price"])

    ax2 = ax1.twinx()
    ax2.bar(merged_df["Date"], merged_df["avg_sentiment"],
            color=COLORS["sentiment"], alpha=0.4, width=0.6, label="Sentiment Score")
    ax2.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax2.set_ylabel("Sentiment Score", color=COLORS["sentiment"], fontsize=12)
    ax2.tick_params(axis="y", labelcolor=COLORS["sentiment"])

    ax1.set_title("Stock Price vs News Sentiment", fontsize=15, fontweight="bold", pad=15)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=45, ha="right")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "2_price_vs_sentiment.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


def plot_correlation_scatter(merged_df: pd.DataFrame, r_value: float):
    """Scatter plot of sentiment score vs next-day price change."""
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = merged_df["dominant_sentiment"].map(COLORS)
    ax.scatter(merged_df["avg_sentiment"], merged_df["Next_Day_Change"],
               c=colors, alpha=0.8, s=80, edgecolors="white", linewidth=0.5)

    # Regression line
    m, b = pd.np.polyfit(merged_df["avg_sentiment"], merged_df["Next_Day_Change"], 1) \
        if hasattr(pd, 'np') else __import__('numpy').polyfit(
            merged_df["avg_sentiment"], merged_df["Next_Day_Change"], 1)
    x_line = pd.Series(merged_df["avg_sentiment"].sort_values())
    ax.plot(x_line, m * x_line + b, color="black", linewidth=1.5,
            linestyle="--", label=f"Trend (r = {r_value})")

    ax.axhline(0, color="grey", linewidth=0.5, linestyle=":")
    ax.axvline(0, color="grey", linewidth=0.5, linestyle=":")

    ax.set_title("Sentiment Score vs Next-Day Price Change", fontsize=14, fontweight="bold")
    ax.set_xlabel("Avg Daily Sentiment Score", fontsize=12)
    ax.set_ylabel("Next-Day Price Change (%)", fontsize=12)

    from matplotlib.patches import Patch
    legend = [Patch(color=COLORS["Positive"], label="Positive"),
              Patch(color=COLORS["Neutral"],  label="Neutral"),
              Patch(color=COLORS["Negative"], label="Negative")]
    ax.legend(handles=legend + ax.get_lines(), loc="upper left")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "3_correlation_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")


def plot_sentiment_price_change_bar(stats_df: pd.DataFrame):
    """Bar chart: average next-day price change per sentiment category."""
    fig, ax = plt.subplots(figsize=(7, 5))

    order = ["Positive", "Neutral", "Negative"]
    stats_df = stats_df[stats_df["Sentiment"].isin(order)]
    stats_df = stats_df.set_index("Sentiment").reindex(order).reset_index()

    bar_colors = [COLORS.get(s, "#999") for s in stats_df["Sentiment"]]
    bars = ax.bar(stats_df["Sentiment"], stats_df["Avg_Next_Day_Change_%"],
                  color=bar_colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, stats_df["Avg_Next_Day_Change_%"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.05 if val >= 0 else -0.15),
                f"{val:+.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Avg Next-Day Price Change by Sentiment", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sentiment Category", fontsize=12)
    ax.set_ylabel("Average Price Change (%)", fontsize=12)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "4_avg_change_by_sentiment.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {path}")
