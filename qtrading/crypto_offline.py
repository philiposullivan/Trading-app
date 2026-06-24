"""
crypto_offline.py -- STEP 31: iterate on the SAVED crypto data (no re-fetch).
Tests several crypto book constructions and gates each, looking for one that is
robust (passes the gate, both halves) rather than just high-return-in-a-regime.

Books tried:
  A. altcoin carry v2 (real funding)
  B. directional TSMOM L/S (already known fragile)
  C. TSMOM long/flat + BTC-regime gate (only risk-on when BTC trends up)
  D. cross-sectional momentum, DOLLAR-NEUTRAL (long top / short bottom movers) --
     market-neutral, the most likely to be regime-robust
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading import crypto_carry2 as c2
from qtrading import crypto_trend as ct

CR = Path("data/crypto")


def load():
    px = pd.read_csv(CR / "trend_prices.csv", index_col=0, parse_dates=True).sort_index()
    fund = pd.read_csv(CR / "funding.csv", index_col=0, parse_dates=True).sort_index()
    return px, fund


def xs_momentum(prices, lookback=30, vol_lb=30, fee=0.001):
    """Cross-sectional momentum, dollar-neutral: each day rank pairs by trailing
    return, long top third / short bottom third, inverse-vol weighted, net zero."""
    rets = prices.pct_change()
    mom = prices / prices.shift(lookback) - 1
    vol = rets.rolling(vol_lb).std()
    out = []
    for d in mom.index:
        m = mom.loc[d].dropna()
        if len(m) < 6:
            out.append((d, 0.0)); continue
        k = max(1, len(m) // 3)
        top = m.nlargest(k).index
        bot = m.nsmallest(k).index
        w = pd.Series(0.0, index=m.index)
        w[top] = 1.0 / len(top)
        w[bot] = -1.0 / len(bot)
        w = w / (vol.loc[d].reindex(w.index).replace(0, np.nan))
        w = w / w.abs().sum()
        out.append((d, w))
    W = pd.DataFrame({d: (w if isinstance(w, pd.Series) else pd.Series(dtype=float))
                      for d, w in out}).T.reindex(columns=prices.columns).fillna(0.0)
    W = W.shift(1)
    gross = (W * rets).sum(axis=1)
    turn = W.diff().abs().sum(axis=1)
    return (gross - turn * fee).dropna()


def regime_tsmom(prices, lookback=60, btc_ma=100, fee=0.001):
    """TSMOM long/flat, but flatten everything when BTC is below its MA."""
    net = ct.tsmom_backtest(prices, lookback=lookback, longshort=False,
                            fee=fee, verbose=False)
    btc = prices.get("BTC/USDT")
    if btc is None:
        return net
    risk_on = (btc > btc.rolling(btc_ma).mean()).reindex(net.index).fillna(False)
    return (net * risk_on.shift(1).fillna(False)).dropna()


def main():
    px, fund = load()
    ppy_c = 365
    print("=" * 70)
    print("STEP 31 -- CRYPTO BOOK EXPERIMENTS (saved data, offline)")
    print(f"  trend {px.shape[1]} pairs x {px.shape[0]} days; "
          f"funding {fund.shape[1]} perps")
    print("=" * 70)

    print("\n A. altcoin carry v2 (real funding):")
    rA = c2.run_backtest(fund, verbose=True)

    print("\n B. directional TSMOM L/S (lb 60):")
    rB = ct.tsmom_backtest(px, lookback=60, verbose=False)
    gate.book_gate(rB.to_numpy(), ppy=ppy_c, name="TSMOM L/S")

    print("\n C. TSMOM long/flat + BTC-200d regime gate:")
    rC = regime_tsmom(px, lookback=60, btc_ma=100)
    gate.book_gate(rC.to_numpy(), ppy=ppy_c, name="TSMOM regime")

    print("\n D. cross-sectional momentum, DOLLAR-NEUTRAL (market-neutral):")
    for lb in (15, 30, 45):
        rD = xs_momentum(px, lookback=lb)
        print(f"   lb={lb}d  Sharpe {gate.sharpe(rD.to_numpy(),ppy_c):5.2f}  "
              f"CAGR {gate.cagr(rD.to_numpy(),ppy_c)*100:+6.1f}%  "
              f"maxDD {gate.maxdd(rD.to_numpy())*100:+6.1f}%  "
              f"half1 {gate.sharpe(rD.to_numpy()[:len(rD)//2],ppy_c):.2f} "
              f"half2 {gate.sharpe(rD.to_numpy()[len(rD)//2:],ppy_c):.2f}")
    rD = xs_momentum(px, lookback=30)
    print("\n   gate on lb=30 dollar-neutral XS-momentum:")
    gate.book_gate(rD.to_numpy(), ppy=ppy_c, name="XS-mom neutral")


if __name__ == "__main__":
    main()
