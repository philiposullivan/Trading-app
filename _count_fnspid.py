"""Quick FNSPID ticker count + sanity check on PIT-feasibility."""
from pathlib import Path
import pandas as pd

pdir = Path("FNSPID/Stock_price/full_history")
files = sorted(pdir.glob("*.csv"))
print(f"Total FNSPID tickers: {len(files)}")

# Sample a few tickers' date ranges
import random
random.seed(42)
sample = random.sample(files, min(8, len(files)))
print("\nSample tickers' date ranges (first/last):")
for p in sample:
    try:
        # read only date column
        d = pd.read_csv(p, usecols=["date"])
        print(f"  {p.stem}: {d.iloc[-1,0]} .. {d.iloc[0,0]}  ({len(d)} rows)")
    except Exception as e:
        print(f"  {p.stem}: ERROR {e}")
