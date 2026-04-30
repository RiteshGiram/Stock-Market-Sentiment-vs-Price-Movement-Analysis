"""
sentiment.py
------------
Runs VADER sentiment analysis on news headlines.
Aggregates daily sentiment scores and classifies them as Positive / Neutral / Negative.
"""

import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon on first run
nltk.download("vader_lexicon", quiet=True)


def score_headlines(news_df: pd.DataFrame) -> pd.DataFrame:
    """
    Score each headline using VADER compound score.
    Adds columns: compound, sentiment_label
    compound score: -1.0 (most negative) to +1.0 (most positive)
    """
    sid = SentimentIntensityAnalyzer()

    def get_compound(text):
        return sid.polarity_scores(str(text))["compound"]

    def get_label(score):
        if score >= 0.05:
            return "Positive"
        elif score <= -0.05:
            return "Negative"
        else:
            return "Neutral"

    news_df = news_df.copy()
    news_df["compound"] = news_df["Headline"].apply(get_compound)
    news_df["sentiment_label"] = news_df["compound"].apply(get_label)

    print(f"[INFO] Scored {len(news_df)} headlines.")
    print(news_df["sentiment_label"].value_counts().to_string())
    return news_df


def aggregate_daily_sentiment(scored_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average compound scores by date to get one sentiment score per day.
    Returns a DataFrame with columns: Date, avg_sentiment, dominant_sentiment
    """
    daily = (
        scored_df.groupby("Date")
        .agg(
            avg_sentiment=("compound", "mean"),
            headline_count=("compound", "count")
        )
        .reset_index()
    )

    def label(score):
        if score >= 0.05:
            return "Positive"
        elif score <= -0.05:
            return "Negative"
        else:
            return "Neutral"

    daily["dominant_sentiment"] = daily["avg_sentiment"].apply(label)
    print(f"[INFO] Aggregated sentiment for {len(daily)} unique dates.")
    return daily
