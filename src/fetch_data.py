"""
fetch_data.py
-------------
Fetches stock price data from Yahoo Finance and news headlines from NewsAPI.
Falls back to sample data if no API key is provided.
"""

import os
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

NEWS_API_KEY = os.getenv("NEWS_API_KEY", "")
STOCK_TICKER = os.getenv("STOCK_TICKER", "RELIANCE.NS")


def fetch_stock_prices(ticker: str = STOCK_TICKER, days: int = 30) -> pd.DataFrame:
    """
    Fetch historical daily closing prices for a stock.
    Returns a DataFrame with columns: Date, Close, Price_Change_Pct
    """
    end = datetime.today()
    start = end - timedelta(days=days)

    print(f"[INFO] Fetching stock data for {ticker}...")
    df = yf.download(ticker, start=start.strftime("%Y-%m-%d"),
                     end=end.strftime("%Y-%m-%d"), progress=False)

    if df.empty:
        print("[WARN] No stock data returned. Using sample data.")
        return _sample_stock_data()

    df = df[["Close"]].reset_index()
    df.columns = ["Date", "Close"]
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    df["Price_Change_Pct"] = df["Close"].pct_change() * 100
    df.dropna(inplace=True)

    print(f"[INFO] Fetched {len(df)} trading days of price data.")
    return df


def fetch_news_headlines(query: str = "Reliance Industries stock", days: int = 30) -> pd.DataFrame:
    """
    Fetch news headlines for a given query using NewsAPI.
    Falls back to sample headlines if API key is missing.
    Returns a DataFrame with columns: Date, Headline
    """
    if not NEWS_API_KEY:
        print("[WARN] No NEWS_API_KEY found. Using sample headlines.")
        return _sample_news_data()

    end = datetime.today()
    start = end - timedelta(days=days)

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "from": start.strftime("%Y-%m-%d"),
        "to": end.strftime("%Y-%m-%d"),
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
        "apiKey": NEWS_API_KEY
    }

    print(f"[INFO] Fetching news headlines for '{query}'...")
    response = requests.get(url, params=params, timeout=10)

    if response.status_code != 200:
        print(f"[WARN] NewsAPI error {response.status_code}. Using sample data.")
        return _sample_news_data()

    articles = response.json().get("articles", [])
    if not articles:
        return _sample_news_data()

    rows = []
    for article in articles:
        date = article.get("publishedAt", "")[:10]
        headline = article.get("title", "")
        if date and headline:
            rows.append({"Date": date, "Headline": headline})

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    print(f"[INFO] Fetched {len(df)} news headlines.")
    return df


# ── Sample Data Fallbacks ──────────────────────────────────────────────────

def _sample_stock_data() -> pd.DataFrame:
    """Returns 20 days of realistic sample stock data (RELIANCE.NS-like)."""
    import numpy as np
    np.random.seed(42)
    dates = pd.bdate_range(end=datetime.today(), periods=20)
    base_price = 2800.0
    prices = [base_price]
    for _ in range(19):
        change = np.random.normal(0, 1.2)
        prices.append(round(prices[-1] * (1 + change / 100), 2))

    df = pd.DataFrame({"Date": dates.date, "Close": prices})
    df["Price_Change_Pct"] = df["Close"].pct_change() * 100
    df.dropna(inplace=True)
    return df


def _sample_news_data() -> pd.DataFrame:
    """Returns sample news headlines with realistic sentiment variety."""
    data = [
        ("2024-11-01", "Reliance Industries reports record quarterly profit, shares surge"),
        ("2024-11-04", "Reliance Jio adds 5 million subscribers in October"),
        ("2024-11-05", "Analysts downgrade Reliance stock amid global oil price concerns"),
        ("2024-11-06", "Reliance Retail expands to 50 new cities, bullish outlook"),
        ("2024-11-07", "Market selloff drags Reliance shares down 2.3% on Friday"),
        ("2024-11-08", "Reliance signs major renewable energy deal worth $10 billion"),
        ("2024-11-11", "Investors cautious as Reliance delays new product launch"),
        ("2024-11-12", "Reliance Industries enters new partnership with global tech firm"),
        ("2024-11-13", "SEBI investigation rumours weigh on Reliance stock"),
        ("2024-11-14", "Strong buying seen in Reliance shares ahead of results"),
        ("2024-11-15", "Reliance Q2 revenue beats estimates; profit up 18% YoY"),
        ("2024-11-18", "Crude oil prices rise, impacting Reliance refinery margins"),
        ("2024-11-19", "Reliance announces buyback program; stock jumps 3%"),
        ("2024-11-20", "Broader market weak; Reliance falls on profit booking"),
        ("2024-11-21", "Reliance 5G rollout ahead of schedule, analysts impressed"),
        ("2024-11-22", "Global recession fears dampen Reliance stock momentum"),
        ("2024-11-25", "Reliance Industries named in Forbes top 50 global companies"),
        ("2024-11-26", "Reliance shares fall as FIIs continue selling pressure"),
        ("2024-11-27", "Strong domestic demand lifts Reliance; stock recovers"),
    ]
    df = pd.DataFrame(data, columns=["Date", "Headline"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df
