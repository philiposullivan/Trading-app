import os
import requests
import pandas as pd
from datetime import datetime, timedelta
import yfinance as yf

# Configuration
API_KEY = "d8putrpr01qr03ncglegd8putrpr01qr03ncglf0"
# Tickers we also fetch news for (Finnhub company-news is per-stock):
TICKERS = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM", "GOOGL", "AMZN",
           "META", "JPM", "BAC", "UNH", "PG", "WMT", "CVX", "CAT", "HON"]
# 11 SPDR sector ETFs for the sector-momentum strategy (point-in-time baskets):
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU",
               "XLB", "XLRE", "XLC"]
ETF = "SPY"
ALL_ASSETS = list(dict.fromkeys(TICKERS + SECTOR_ETFS + [ETF]))

# Setup output directory
output_dir = "data"
os.makedirs(output_dir, exist_ok=True)

# Define Date Ranges dynamically
today = datetime.today()
# ~5 years so the 200d MA + 12m momentum lookbacks are valid well before 2024.
price_start_date = (today - timedelta(days=1900)).strftime('%Y-%m-%d')
news_start_date = (today - timedelta(days=15)).strftime('%Y-%m-%d')
end_date = today.strftime('%Y-%m-%d')

print(f"=== INITIALIZING DATA PIPELINE ===")
print(f"Target Tickers: {TICKERS}")
print(f"Benchmark: {ETF}")
print(f"Price History Range (180 days lookback): {price_start_date} to {end_date}")
print(f"News Coverage Range (15 days lookback): {news_start_date} to {end_date}")
print("==================================\n")


# -------------------------------------------------------------
# STEP 1: Fetch and Save Price Data
# -------------------------------------------------------------
print("[1/2] Downloading price data from Yahoo Finance...")
try:
    # Fetch raw price data: group_by='column' + auto_adjust=False so we get
    # the MultiIndex yfinance returns, with Adj Close as a separate field.
    # period='max' gives the full available history per ticker (some sector
    # ETFs only list in 2015+); we filter later if needed.
    price_data = yf.download(ALL_ASSETS, start=price_start_date, end=end_date,
                            group_by='column', auto_adjust=False,
                            actions=False, progress=True)

    if price_data.empty:
        raise ValueError("Yfinance returned an empty DataFrame.")

    # Save 1: Save full raw OHLCV data
    raw_csv_path = os.path.join(output_dir, "live_prices_raw.csv")
    price_data.to_csv(raw_csv_path)
    print(f"✔ Full raw price data saved to: {raw_csv_path}")

    # Save 2: Save simplified Close-only prices to bypass Multi-Index parsing bugs
    if 'Close' in price_data.columns.get_level_values(0):
        close_prices = price_data['Close']
        close_csv_path = os.path.join(output_dir, "live_prices_close.csv")
        close_prices.to_csv(close_csv_path)
        print(f"✔ Simplified Close-only prices saved to: {close_csv_path}")

    # Save 3: per-ticker FNSPID-format files so the backtest tools can read them.
    # Point FNSPID_DIR at data/sector_history and run sectoretf / ev_strategy.
    fns_dir = os.path.join(output_dir, "sector_history", "Stock_price", "full_history")
    os.makedirs(fns_dir, exist_ok=True)
    written = 0
    for t in ALL_ASSETS:
        try:
            sub = price_data.xs(t, axis=1, level=1)
            # drop rows where ALL of OHLCV are NaN for this ticker (preserves
            # full date range, only drops pre-listing rows for that name)
            sub = sub.dropna(how="all")
            adj = sub["Adj Close"] if "Adj Close" in sub.columns else sub["Close"]
            out = pd.DataFrame({
                "date": sub.index.strftime("%Y-%m-%d"),
                "volume": sub["Volume"].values, "open": sub["Open"].values,
                "high": sub["High"].values, "low": sub["Low"].values,
                "close": sub["Close"].values, "adj close": adj.values,
            }).dropna(subset=["close"])
            if len(out):
                out.to_csv(os.path.join(fns_dir, f"{t}.csv"), index=False)
                written += 1
        except Exception as werr:
            print(f"   (FNSPID-format write skipped for {t}: {werr})")
    print(f"✔ Wrote {written} FNSPID-format files to: {fns_dir}")
    print(f"  Next: set FNSPID_DIR={os.path.join(output_dir, 'sector_history')} and run:")
    print("        python -c \"import sectoretf; sectoretf.run('2024-06-01','2026-12-31')\"")

except Exception as e:
    print(f"❌ Error downloading prices: {e}")


# -------------------------------------------------------------
# STEP 2: Fetch and Save Company News
# -------------------------------------------------------------
print("\n[2/2] Querying Finnhub API for financial news...")
all_news = []

for ticker in TICKERS:
    print(f"Fetching news for {ticker}...")
    url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={news_start_date}&to={end_date}&token={API_KEY}"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            ticker_news = response.json()
            if isinstance(ticker_news, list) and len(ticker_news) > 0:
                for item in ticker_news:
                    item['ticker'] = ticker
                all_news.extend(ticker_news)
                print(f"   ✔ Retrieved {len(ticker_news)} articles.")
            else:
                print(f"   ℹ No articles found for {ticker} in this range.")
        elif response.status_code == 429:
            print(f"   ❌ Rate limit hit (429). Finnhub free tier limits to 60 calls/min.")
        else:
            print(f"   ❌ API returned status code {response.status_code}")
    except Exception as e:
        print(f"   ❌ Request error for {ticker}: {e}")

# Process and Save News
if all_news:
    news_df = pd.DataFrame(all_news)
    
    # Process UNIX timestamp to human-readable format
    if 'datetime' in news_df.columns:
        news_df['datetime'] = pd.to_datetime(news_df['datetime'], unit='s')
    
    # Sort chronologically (newest first)
    news_df = news_df.sort_values(by='datetime', ascending=False)
    
    news_csv_path = os.path.join(output_dir, "live_news.csv")
    news_df.to_csv(news_csv_path, index=False)
    print(f"\n✔ News processing complete! Saved to: {news_csv_path}")
    print(f"   Total news items collected: {len(news_df)}")
else:
    print("\n❌ News pipeline failed: No articles were collected.")

print("\n=== PIPELINE RUN COMPLETE ===")