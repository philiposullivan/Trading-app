"""
crypto_intraday.py -- STEP 36: the BREADTH lever (untested until now).

Every prior book was daily/monthly. Intraday gives hundreds of near-independent
bets per pair per year -- the one mathematically clean way to lift Sharpe and
return density (the Medallion regime). We test intraday cross-sectional
mean-reversion and momentum on HOURLY bars across many crypto pairs, dollar-
neutral, net of realistic taker fees.

Public hourly OHLCV via ccxt, NO key. Fetch on the user machine; logic validated
offline on synthetic. Keep an OPEN mind: this is a genuinely new lever.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate

UNIVERSE = [f"{c}/USDT" for c in
            ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "LINK",
             "DOT", "LTC", "TRX", "ATOM", "UNI", "BCH", "FIL", "APT", "NEAR",
             "ARB", "OP", "INJ", "SUI"]]


def fetch_hourly(symbols=UNIVERSE, exchange="bybit", days=120):
    import ccxt, time
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    since0 = ex.milliseconds() - days * 86400 * 1000
    out = {}
    for s in symbols:
        try:
            rows, cur = [], since0
            while True:
                o = ex.fetch_ohlcv(s, "1h", since=cur, limit=1000)
                if not o:
                    break
                rows += o
                cur = o[-1][0] + 1
                if len(o) < 1000:
                    break
                time.sleep(ex.rateLimit / 1000)
            if rows:
                df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"])
                df["ts"] = pd.to_datetime(df["ts"], unit="ms")
                out[s] = df.set_index("ts")["c"].astype(float)
        except Exception as e:
            print(f"  {s}: {type(e).__name__} {str(e)[:30]}")
    return pd.DataFrame(out).sort_index()


def xs_book(prices, lookback=6, hold=6, kind="reversal", fee=0.0006, verbose=True):
    """Dollar-neutral cross-sectional book on hourly bars.
    kind='reversal' longs recent losers; 'momentum' longs recent winners.
    Rebalance every `hold` hours; net taker fees on turnover."""
    rets = prices.pct_change()
    sig = prices / prices.shift(lookback) - 1
    if kind == "reversal":
        sig = -sig
    idx = prices.index
    W = pd.DataFrame(0.0, index=idx, columns=prices.columns)
    for i in range(lookback, len(idx), hold):
        s = sig.iloc[i].dropna()
        if len(s) < 6:
            continue
        k = max(1, len(s) // 3)
        w = pd.Series(0.0, index=s.index)
        w[s.nlargest(k).index] = 1.0 / k
        w[s.nsmallest(k).index] = -1.0 / k
        W.iloc[i:i + hold] = W.iloc[i:i + hold].add(w, axis=1).fillna(0.0).values \
            if False else w.reindex(prices.columns).fillna(0.0).values
    W = W.shift(1)
    gross = (W * rets).sum(axis=1)
    turn = W.diff().abs().sum(axis=1)
    net = (gross - turn * fee).dropna()
    ppy = 24 * 365
    if verbose:
        print(f"  {prices.shape[1]} pairs, {len(net)} hourly bars, {kind}, "
              f"lb={lookback}h hold={hold}h, fee {fee*100:.2f}%")
        gate.book_gate(net.to_numpy(), ppy=ppy, name=f"intraday {kind}")
    return net


def sweep(prices):
    ppy = 24 * 365
    print("\n  sweep (kind/lb/hold -> Sharpe / CAGR / maxDD):")
    for kind in ("reversal", "momentum"):
        for lb in (3, 6, 12, 24):
            net = xs_book(prices, lookback=lb, hold=lb, kind=kind, verbose=False)
            print(f"    {kind:<9} lb={lb:>2}h  Sharpe {gate.sharpe(net.to_numpy(),ppy):5.2f}"
                  f"  CAGR {gate.cagr(net.to_numpy(),ppy)*100:+7.1f}%  "
                  f"maxDD {gate.maxdd(net.to_numpy())*100:+6.1f}%")


def synthetic(n=15, bars=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=bars, freq="h")
    cols = {}
    for j in range(n):
        # mean-reverting around a slow trend -> reversal should profit
        x = np.zeros(bars); lvl = 0.0
        for i in range(bars):
            lvl = 0.999 * lvl + rng.normal(0, 0.002)
            x[i] = lvl
        cols[f"C{j}"] = 100 * np.exp(x)
    return pd.DataFrame(cols, index=idx)


def _selftest():
    print("=" * 64)
    print("INTRADAY CRYPTO -- offline logic test (synthetic mean-reverting)")
    print("=" * 64)
    px = synthetic()
    xs_book(px, lookback=6, hold=6, kind="reversal")
    sweep(px)
    print("\n  OK. Run live: python crypto_intraday.py live")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "live":
        px = fetch_hourly()
        px.to_csv("data/crypto/intraday_prices.csv")
        print(f"fetched+saved {px.shape}")
        xs_book(px, lookback=6, hold=6, kind="reversal")
        xs_book(px, lookback=6, hold=6, kind="momentum")
        sweep(px)
    else:
        _selftest()
