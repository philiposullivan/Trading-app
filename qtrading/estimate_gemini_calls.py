"""Estimate Gemini API calls needed for Task 3 sentiment scoring.

We need to count (ticker x month) cells in the FNSPID news archive, because
that is the natural batch unit: one Gemini call scores all headlines for a
given ticker in a given month (<= ~100 headlines per call, well under token cap).
"""
import os
os.environ['FNSPID_DIR'] = 'FNSPID'
import pandas as pd
import time

CSV = 'FNSPID/Stock_news/nasdaq_exteral_data.csv'
t0 = time.time()

# Read in chunks: just Date + Stock_symbol (the columns we need for the cell count)
chunk_iter = pd.read_csv(
    CSV,
    usecols=['Date', 'Stock_symbol'],
    chunksize=500_000,
    dtype={'Stock_symbol': str},
)

total_rows = 0
total_cells = 0           # sum over chunks of nunique(ticker, month) -- but this is an over-count
ticker_set = set()
date_min = None
date_max = None
# We need (ticker, year-month) cells. Accumulate per-chunk unique combos.
all_cells = set()

print(f"[scan] Streaming {CSV}... (this will take a few minutes for 22 GB)")
for i, chunk in enumerate(chunk_iter):
    total_rows += len(chunk)
    # Parse date: '2023-12-16 23:00:00 UTC' -> strip ' UTC'
    d = chunk['Date'].str.replace(' UTC', '', regex=False)
    d = pd.to_datetime(d, errors='coerce')
    # month period
    ym = d.dt.to_period('M').astype(str)
    cell = chunk['Stock_symbol'].astype(str) + '|' + ym
    # unique cells in this chunk
    uniq = cell.unique()
    all_cells.update(uniq.tolist())
    # date range
    if date_min is None:
        date_min = d.min(); date_max = d.max()
    else:
        date_min = min(date_min, d.min())
        date_max = max(date_max, d.max())
    if (i + 1) % 20 == 0:
        print(f"  scanned {(i+1)*500_000:,} rows, {len(all_cells):,} unique (ticker|month) cells so far, {time.time()-t0:.0f}s")

print("\n=== FNSPID NEWS ARCHIVE STRUCTURE ===")
print(f"Total rows (headlines): {total_rows:,}")
print(f"Date range: {date_min} to {date_max}")
print(f"Unique (ticker, month) cells (=Gemini calls for full archive): {len(all_cells):,}")

# With a 200-ticker universe (PIT), how many cells?
# We don't actually need to scan all 7000 tickers. But the full-archive count
# tells us the upper bound. For the live strategy we only care about the
# universe we backtest (e.g. top-200 PIT). So we report both:

print(f"\n=== API CALL ESTIMATE ===")
print(f"Full-archive upper bound: {len(all_cells):,} Gemini calls")
print(f"  @ 4 keys x 500/day = 2000/day -> {len(all_cells)/2000:.1f} days")
print(f"  @ 4.3s/call throttle (14/min) -> {len(all_cells)/14/60:.1f} hours of wall time")
