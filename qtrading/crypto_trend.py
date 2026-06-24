"""
crypto_trend.py -- STEP 31: time-series-momentum (TSMOM) trend book on crypto.

Crypto is the one retail-accessible asset class with high return density and low
equity correlation. TSMOM (long when trending up, short/flat when down, scaled by
inverse vol) is the classic way to harvest its trends. Public spot OHLCV via ccxt
needs NO API key.

Two halves like crypto_carry.py:
  - LIVE fetch (ccxt) -> runs on the user's machine (sandbox shell is net-blocked).
  - BACKTEST + gate -> works on any price panel; validated offline on synthetic.

Honest expectation (research, STEP 30): Sharpe ~1, HIGH vol, regime-dependent.
A higher-return, higher-risk sleeve, not a guaranteed 46%/yr.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate

UNIVERSE = [f"{c}/USDT" for c in
            ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "AVAX", "LINK",
             "DOT", "LTC", "TRX", "MATIC", "ATOM", "UNI", "BCH", "FIL", "APT",
             "NEAR", "ARB", "OP", "INJ", "SUI", "SEI"]]


# --------------------------------------------------------------------------- #
# LIVE fetch (user machine)
# --------------------------------------------------------------------------- #
def fetch_ohlcv_panel(symbols=UNIVERSE, exchange="binance", timeframe="1d", days=1100):
    import ccxt, time
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    since0 = ex.milliseconds() - days * 86400 * 1000
    out = {}
    for s in symbols:
        try:
            rows, cursor = [], since0
            while True:
                o = ex.fetch_ohlcv(s, timeframe, since=cursor, limit=1000)
                if not o:
                    break
                rows += o
                cursor = o[-1][0] + 1
                if len(o) < 1000:
                    break
                time.sleep(ex.rateLimit / 1000)
            if rows:
                df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v"])
                df["ts"] = pd.to_datetime(df["ts"], unit="ms")
                out[s] = df.set_index("ts")["c"].astype(float)
        except Exception as e:
            print(f"  {s}: {type(e).__name__} {str(e)[:40]}")
    return pd.DataFrame(out).sort_index()


# --------------------------------------------------------------------------- #
# BACKTEST + gate
# --------------------------------------------------------------------------- #
def tsmom_backtest(prices, lookback=60, vol_lb=30, target_vol=0.60,
                   fee=0.001, longshort=True, verbose=True):
    rets = prices.pct_change()
    mom = prices / prices.shift(lookback) - 1
    sgn = np.sign(mom) if longshort else (mom > 0).astype(float)
    vol = rets.rolling(vol_lb).std() * np.sqrt(365)
    w = (sgn * (target_vol / vol)).clip(-3, 3)
    w = w.shift(1)                                  # trade next day (no lookahead)
    gw = w.abs().sum(axis=1).replace(0, np.nan)
    gross = (w * rets).sum(axis=1) / gw
    turn = w.diff().abs().sum(axis=1) / gw
    net = (gross - turn * fee).dropna()
    if verbose:
        ann = net.std() * np.sqrt(365)
        print(f"  pairs {prices.shape[1]}, {len(net)} days "
              f"{net.index[0].date()}..{net.index[-1].date()}, "
              f"lookback {lookback}d, {'L/S' if longshort else 'L/flat'}")
        print(f"  realized vol {ann*100:.0f}%/yr, fee {fee*100:.1f}%/turn")
        gate.book_gate(net.to_numpy(), ppy=365, name="crypto TSMOM")
    return net


def sweep(prices):
    """Robustness: a real trend edge survives across lookbacks; overfit dies."""
    print("\n  lookback robustness (Sharpe / CAGR / maxDD):")
    for lb in (30, 45, 60, 90, 120):
        net = tsmom_backtest(prices, lookback=lb, verbose=False)
        print(f"    {lb:>3}d  Sharpe {gate.sharpe(net.to_numpy(),365):5.2f}  "
              f"CAGR {gate.cagr(net.to_numpy(),365)*100:+6.1f}%  "
              f"maxDD {gate.maxdd(net.to_numpy())*100:+6.1f}%")


# --------------------------------------------------------------------------- #
# offline synthetic test
# --------------------------------------------------------------------------- #
def synthetic_panel(n=12, days=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days, freq="D")
    cols = {}
    for j in range(n):
        # trending GBM with regime persistence -> TSMOM should profit
        drift = rng.normal(0, 0.0015, days)
        drift = pd.Series(drift).rolling(40, min_periods=1).mean().to_numpy()
        shock = rng.normal(0, 0.04, days)
        p = 100 * np.exp(np.cumsum(drift + shock))
        cols[f"C{j}"] = p
    return pd.DataFrame(cols, index=idx)


def _selftest():
    print("=" * 66)
    print("CRYPTO TSMOM -- offline logic test (synthetic trending panel)")
    print("=" * 66)
    px = synthetic_panel()
    net = tsmom_backtest(px, lookback=60)
    sweep(px)
    print("\n  OK: TSMOM backtest runs, vol-targets, nets fees. Run live with:")
    print("    python -c \"import crypto_trend as t; p=t.fetch_ohlcv_panel(); "
          "t.tsmom_backtest(p); t.sweep(p)\"")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "live":
        px = fetch_ohlcv_panel()
        print(f"fetched {px.shape[1]} pairs x {px.shape[0]} days")
        tsmom_backtest(px, lookback=60)
        sweep(px)
    else:
        _selftest()
