"""
Pull a WIDE universe of daily prices (2015 to today) into FNSPID-compatible
per-ticker CSVs, so the strategy can be tested on current 2024-2026 conditions.

Why: FNSPID ends in 2023, and pull_data_for_test.py only fetched 6 tickers. A
cross-sectional strategy needs hundreds of names. This writes one CSV per ticker
in the same format FNSPID uses, into data/universe_history/Stock_price/full_history/.

Then point the tools at it and run the current-conditions out-of-sample test:

  python pull_universe.py
  # in .env:  FNSPID_DIR=data/universe_history
  python -c "import fnspid, ev_strategy; \
             U=[t for t in fnspid.available_tickers() if t!='SPY']; \
             ev_strategy.run_oos(U, train_end_year=2024, test_start=2025, test_end=2026)"
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from qtrading import config

try:
    import yfinance as yf
except Exception:
    yf = None

OUT_DIR = config.DATA_DIR / "universe_history" / "Stock_price" / "full_history"
START = "2015-01-01"


def run(tickers=None, start=START):
    if yf is None:
        print("yfinance not installed. pip install yfinance")
        return
    tickers = list(dict.fromkeys((tickers or config.DEFAULT_UNIVERSE) + ["SPY"]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Pulling {len(tickers)} tickers from {start} -> today into {OUT_DIR}")
    ok = 0
    for i, t in enumerate(tickers, 1):
        try:
            df = yf.Ticker(t).history(start=start, auto_adjust=False)
        except Exception as e:
            print(f"  {t}: error {type(e).__name__}")
            continue
        if df is None or df.empty:
            print(f"  {t}: no data")
            continue
        adj = df["Adj Close"] if "Adj Close" in df.columns else df["Close"]
        out = pd.DataFrame({
            "date": df.index.strftime("%Y-%m-%d"),
            "volume": df["Volume"].values,
            "open": df["Open"].values,
            "high": df["High"].values,
            "low": df["Low"].values,
            "close": df["Close"].values,
            "adj close": adj.values,
        })
        out.to_csv(OUT_DIR / f"{t}.csv", index=False)
        ok += 1
        if i % 20 == 0:
            print(f"  {i}/{len(tickers)} done")
        time.sleep(0.3)  # be gentle with the free endpoint
    print(f"Saved {ok} tickers. Set FNSPID_DIR={OUT_DIR.parent.parent} and run the "
          "current-conditions test (see this file's docstring).")


if __name__ == "__main__":
    run()
