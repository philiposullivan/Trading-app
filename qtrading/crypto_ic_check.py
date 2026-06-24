"""Sanity-check crypto IC across multiple forward horizons."""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yfinance as yf
from qtrading import crypto

print("Pulling crypto data via yfinance...")
symbols = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "ADA-USD",
           "AVAX-USD", "LINK-USD", "DOT-USD", "MATIC-USD", "LTC-USD",
           "BCH-USD", "ATOM-USD", "UNI-USD", "DOGE-USD", "ETC-USD"]
cl, vol = {}, {}
for s in symbols:
    df = yf.Ticker(s).history(period="5y")
    if not df.empty:
        cl[s], vol[s] = df["Close"], df["Volume"]
close = pd.DataFrame(cl).dropna(how="all")
volume = pd.DataFrame(vol).reindex_like(close)
print("close shape:", close.shape, close.index.min(), close.index.max())

sig = crypto.composite_signal(close, volume, bars_per_day=1)
print("signal shape:", sig.shape)

# Test multiple forward horizons
for h in [1, 3, 5, 10, 21, 63]:
    fwd = close.pct_change(h).shift(-h)
    ics = []
    for t in sig.index.intersection(fwd.index):
        s = sig.loc[t].dropna()
        f = fwd.loc[t].reindex(s.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) > 20:
        m = float(np.mean(ics))
        sd = float(np.std(ics))
        ir = m / sd * np.sqrt(len(ics)) if sd > 0 else 0
        print("  horizon {:2d}d: IC {:+.4f}  IR {:+.2f}  n={}".format(
            h, m, ir, len(ics)))

# Per-signal decomposition: each component IC
print("\n--- Per-signal-component IC (5d fwd) ---")
ret = close.pct_change()
d = 1
mom = close.shift(20 * d) / close.shift(120 * d) - 1
rv = ret.rolling(120 * d).std()
riskadj = (close / close.shift(60 * d) - 1) / rv.replace(0, np.nan)
dv = close * volume
amihud = (ret.abs() / dv.replace(0, np.nan)).rolling(60 * d).mean()

for name, s in [("momentum_120", mom), ("riskadj", riskadj), ("amihud", amihud)]:
    fwd = close.pct_change(5).shift(-5)
    ics = []
    for t in s.index.intersection(fwd.index):
        ss = s.loc[t].dropna()
        f = fwd.loc[t].reindex(ss.index).dropna()
        if len(f) < 5:
            continue
        ic, _ = spearmanr(ss.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if ics:
        print("  {:12s}: IC {:+.4f}  n={}".format(name, np.mean(ics), len(ics)))
