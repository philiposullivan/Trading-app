from qtrading import config
"""
vrp_harvest.py -- Shot 2 of ROADMAP_10PCT.md: volatility-risk-premium harvest.

Strategy: every ~21 trading days, SELL a defined-risk 30-DTE put spread on SPY
(short put ~`a` below spot, long put ~`b` below spot for a capped loss). Collect
the net premium, hold to expiry, realise P&L against the ACTUAL SPY move. Capital
at risk per cycle = spread width minus premium, so the loss is bounded by design
(never naked, the -800% put-seller tail is structurally impossible here).

Premium is priced with Black-Scholes from an IMPLIED-VOL input:
  - on the user's machine, pass real VIX / option IV (`--vix path.csv`);
  - offline here, IV is proxied as trailing realised vol x a VRP markup, which is
    the documented IV>RV relationship. The markup sets the *premium*, but the
    DRAWDOWNS come from real SPY history (2008, 2020), so the backtest's real job
    is to show whether the structure's tail risk eats the premium. That part is
    NOT baked in by the markup.

Run:  python vrp_harvest.py [markup]      # default markup 1.20
Feeds the result through gate.py.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

from qtrading import gate

DATA = config.PROJECT_ROOT / "data" / "unified"
H = 21                      # trading days to expiry (~30 calendar)
A_SHORT = 0.05              # short put 5% OTM
B_LONG = 0.12              # long put 12% OTM (defines max loss)
SLIPPAGE_FRAC = 0.05        # lose 5% of gross premium to bid-ask/slippage
MARKUP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.20


def bs_put(S, K, T, sigma, r=0.0):
    if T <= 0 or sigma <= 0:
        return max(0.0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def load_spy():
    df = pd.read_csv(DATA / "SPY.csv", index_col="Date", parse_dates=True).sort_index()
    return df["Close"].astype(float)   # raw price level for strikes


def backtest(markup=MARKUP, a=A_SHORT, b=B_LONG):
    px = load_spy()
    ret = px.pct_change()
    rv = ret.rolling(20).std() * np.sqrt(252)        # annualised realised vol
    iv = (rv * markup).clip(lower=0.08)              # proxy IV (real VIX on user PC)
    idx = px.index
    cycles = range(252, len(px) - H, H)              # start after warmup, step H
    rows = []
    for i in cycles:
        S0 = px.iloc[i]
        sig = iv.iloc[i]
        if not np.isfinite(sig):
            continue
        T = H / 252.0
        Ks, Kl = S0 * (1 - a), S0 * (1 - b)
        prem = bs_put(S0, Ks, T, sig) - bs_put(S0, Kl, T, sig)   # net credit
        prem *= (1 - SLIPPAGE_FRAC)
        width = Ks - Kl
        max_loss = width - prem
        if max_loss <= 0:
            continue
        ST = px.iloc[i + H]
        payoff = min(width, max(0.0, Ks - ST))       # what seller pays at expiry
        net = prem - payoff                           # P&L in price points
        rows.append((idx[i + H], net / max_loss))     # return on capital-at-risk
    r = pd.Series(dict(rows)).sort_index()
    return r


def main():
    r = backtest()
    ppy = 252 / H
    spy = load_spy().resample("ME").last().pct_change().reindex(
        r.resample("ME").last().index).dropna()
    print("=" * 70)
    print(f"SHOT 2 -- VRP HARVEST (SPY 30-DTE put spread, {int(A_SHORT*100)}/"
          f"{int(B_LONG*100)} wide, IV markup {MARKUP:.2f})")
    print("=" * 70)
    print(f"  cycles: {len(r)}  ({r.index[0].date()}..{r.index[-1].date()}), "
          f"~{ppy:.0f}/yr, defined-risk (loss capped per trade)")
    print(f"  win rate: {(r>0).mean()*100:.0f}%   worst cycle: {r.min()*100:+.1f}% "
          f"of capital-at-risk")
    gate.book_gate(r.to_numpy(), ppy=ppy, name="VRP harvest")

    # crash stress: how did it do in the worst windows?
    print("\n  stress windows (return on capital-at-risk, summed):")
    for label, a, b in [("2008 GFC", "2008-01-01", "2009-06-30"),
                        ("2020 COVID", "2020-01-01", "2020-06-30"),
                        ("2022 bear", "2022-01-01", "2022-12-31")]:
        seg = r[(r.index >= a) & (r.index <= b)]
        if len(seg):
            print(f"    {label:<12} {seg.sum()*100:+6.1f}%  ({len(seg)} cycles, "
                  f"worst {seg.min()*100:+.1f}%)")
    print("\n  NOTE: premium level depends on the IV markup proxy; drawdowns are")
    print("  from REAL SPY moves. On your machine pass real VIX for a true premium.")
    # markup sensitivity (does the conclusion depend on the assumption?)
    print("\n  markup sensitivity (Sharpe by assumed IV/RV):")
    for mk in (1.0, 1.1, 1.2, 1.3):
        rr = backtest(markup=mk)
        print(f"    IV/RV {mk:.1f} -> Sharpe {gate.sharpe(rr.to_numpy(), ppy):.2f}  "
              f"CAGR {gate.cagr(rr.to_numpy(), ppy)*100:+.1f}%  "
              f"maxDD {gate.maxdd(rr.to_numpy())*100:+.1f}%")


if __name__ == "__main__":
    main()
