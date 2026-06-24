"""Crypto: tuned composite (Amihud reversed) + vol-targeted backtest on the
2021-2026 yfinance sample. Decision: is IC clearly above 0.08 after correction?
"""
import os
os.environ['PYTHONIOENCODING'] = 'utf-8'
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yfinance as yf


def z(x):
    return x.sub(x.mean(1), axis=0).div(x.std(1).replace(0, np.nan), axis=0)


def composite_tuned(close, volume, bars_per_day=1, amihud_sign=-1):
    """Tuned composite: momentum + risk-adjusted momentum + amihud_sign * Amihud.
    Default flips Amihud because the 5d-fwd IC was -0.069 (reversal signal)."""
    ret = close.pct_change()
    d = bars_per_day
    mom = close.shift(20 * d) / close.shift(120 * d) - 1
    rv = ret.rolling(120 * d).std()
    riskadj = (close / close.shift(60 * d) - 1) / rv.replace(0, np.nan)
    dv = close * volume
    amihud = (ret.abs() / dv.replace(0, np.nan)).rolling(60 * d).mean()
    return z(mom) + z(riskadj) + amihud_sign * z(amihud)


def ic_stats(signal, fwd, min_n=5):
    ics = []
    for t in signal.index.intersection(fwd.index):
        s = signal.loc[t].dropna()
        f = fwd.loc[t].reindex(s.index).dropna()
        if len(f) < min_n:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
    if len(ics) < 20:
        return None
    m = float(np.mean(ics))
    sd = float(np.std(ics))
    return m, sd, m / sd * np.sqrt(len(ics)) if sd > 0 else 0, len(ics)


def backtest(close, signal, top=5, rebal=5, cost_bps=25, periods_per_year=365,
             target_vol=None, vol_lookback=20, max_exposure=1.0):
    ret = close.pct_change()
    dates = close.index[::rebal]
    prev, rr, exps = set(), [], []
    cost = cost_bps / 10000.0
    for k in range(1, len(dates)):
        s = signal.loc[:dates[k - 1]].iloc[-1].dropna()
        picks = list(s.sort_values(ascending=False).head(top).index)
        seg = close.loc[dates[k - 1]:dates[k]]
        r = (seg[picks].iloc[-1] / seg[picks].iloc[0] - 1).mean() if picks and len(seg) > 1 else 0.0
        exp = 1.0
        if target_vol:
            sub_ret = ret[picks].loc[:dates[k - 1]].iloc[max(0, -vol_lookback):]
            rv = sub_ret.std().mean() if picks else np.nan
            rv_ann = rv * np.sqrt(periods_per_year) if rv and np.isfinite(rv) and rv > 0 else None
            if rv_ann:
                exp = min(max_exposure, target_vol / rv_ann)
        r = exp * r - len(set(picks) ^ prev) / max(top, 1) * cost
        prev = set(picks)
        rr.append(r)
        exps.append(exp)
    r = pd.Series(rr, index=dates[1:])
    eq = (1 + r).cumprod()
    n = len(r)
    pp = periods_per_year / rebal
    cagr = eq.iloc[-1] ** (pp / n) - 1 if n else 0
    sharpe = (r.mean() * pp) / (r.std() * np.sqrt(pp)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    q = (1 + r).resample("QE").prod() - 1
    return dict(cagr=round(cagr * 100, 1), sharpe=round(float(sharpe), 2),
                maxdd=round(float(dd) * 100, 1),
                avg_q=round(float(q.mean()) * 100, 2),
                best_q=round(float(q.max()) * 100, 2),
                worst_q=round(float(q.min()) * 100, 2),
                pct_ge10=round(float((q >= 0.10).mean()) * 100, 0),
                n=n)


if __name__ == "__main__":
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
    print("n assets:", close.shape[1], "n days:", close.shape[0])

    # Test 4 amihud signs at multiple horizons
    print("\n--- IC by Amihud sign convention (forward horizon 5d) ---")
    fwd = close.pct_change(5).shift(-5)
    for amihud_sign in [-1, 0, 1]:
        sig = composite_tuned(close, volume, amihud_sign=amihud_sign)
        out = ic_stats(sig, fwd)
        if out:
            print("  amihud_sign={:+d}: IC {:+.4f} IR {:+.2f} n={}".format(
                amihud_sign, out[0], out[2], out[3]))

    # Use the tuned one (Amihud subtracted) and run backtests
    print("\n--- Tuned composite backtest (vol-target 0.40, max exp 1) ---")
    sig = composite_tuned(close, volume, amihud_sign=-1)
    for top in [3, 5, 8]:
        for rebal in [5, 10]:
            for tv in [None, 0.40]:
                bt = backtest(close, sig, top=top, rebal=rebal,
                              cost_bps=25, target_vol=tv)
                print("  top={} rebal={} tv={}: {}".format(
                    top, rebal, tv if tv else "None", bt))
    print("\n  (Crypto claim pacing: target is +10%/qtr; need to see qtr_mean"
          "  >=10% AND worst_q not below -20%.)")
