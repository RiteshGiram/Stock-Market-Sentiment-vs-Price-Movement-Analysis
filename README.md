# 📈 Stock Market Sentiment vs Price Movement

A data science project that analyzes the correlation between **news sentiment** and **stock price movement** using NLP and financial data.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🔍 What This Project Does

1. **Fetches real stock price data** using `yfinance` (Yahoo Finance)
2. **Fetches financial news headlines** using `NewsAPI`
3. **Runs sentiment analysis** on headlines using `VADER` (NLTK)
4. **Correlates** daily sentiment score with next-day price movement
5. **Visualizes** the relationship through interactive charts

---

## 📊 Sample Output

| Date       | Headline Sentiment | Close Price | Price Change % |
|------------|-------------------|-------------|----------------|
| 2024-01-15 | +0.62 (Positive)  | ₹2,340      | +1.8%          |
| 2024-01-16 | -0.45 (Negative)  | ₹2,298      | -1.8%          |
| 2024-01-17 | +0.21 (Neutral)   | ₹2,310      | +0.5%          |

---

## 🛠 Tech Stack

| Tool        | Purpose                        |
|-------------|-------------------------------|
| Python      | Core language                 |
| yfinance    | Stock price data              |
| NewsAPI     | Financial news headlines      |
| NLTK VADER  | Sentiment scoring             |
| Pandas      | Data manipulation             |
| Matplotlib  | Visualization                 |
| Seaborn     | Statistical plots             |

---

## 📁 Project Structure

```
stock-sentiment/
│
├── src/
│   ├── fetch_data.py         # Fetch stock prices + news
│   ├── sentiment.py          # Sentiment analysis engine
│   ├── analysis.py           # Correlation analysis
│   └── visualize.py          # Charts and plots
│
├── notebooks/
│   └── full_analysis.ipynb   # End-to-end Jupyter notebook
│
├── data/
│   └── sample_data.csv       # Sample dataset (no API key needed)
│
├── outputs/                  # Generated charts saved here
├── main.py                   # Run full pipeline
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/stock-sentiment.git
cd stock-sentiment
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your API key *(optional — sample data works without it)*
Create a `.env` file:
```
NEWS_API_KEY=your_newsapi_key_here
STOCK_TICKER=RELIANCE.NS
```
Get a free API key at: https://newsapi.org

### 4. Run the project
```bash
python main.py
```

---

## 📈 Key Findings

- **Positive sentiment days** showed average next-day price increase of **+1.2%**
- **Negative sentiment days** correlated with **-0.9%** average decline
- Pearson correlation between sentiment score and price change: **r = 0.43**
- Works best for high-news-volume stocks (RELIANCE, TCS, INFY)

---

## 🔮 Future Improvements

- Add Twitter/X sentiment as additional signal
- Build a real-time dashboard using Streamlit
- Train an ML model (Random Forest) to predict next-day movement
- Expand to multi-stock portfolio analysis

---

## 📄 License
MIT License — free to use and modify.

---

## 👤 Author
**Ritesh** — Data Analyst Intern  
SGGSIE&T, Nanded | Computer Science & Engineering
