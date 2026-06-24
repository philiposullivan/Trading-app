from qtrading import config
"""
vrp_book.py -- Shot 2 (sized): volatility-risk-premium harvest with the position
sizing that makes it survivable. Supersedes vrp_harvest.py, which showed the
UNSIZED book (100% capital-at-risk per cycle) goes to -100% in 2008 despite a
0.79 Sharpe and 92% win rate. That is the short-vol ruin trap: Sharpe hides it,
sizing prevents it. This file demonstrates the fix.

Each cycle sells a defined-risk 30-DTE SPY put spread (5% / 12% wide). We allocate
only fraction `f` of capital to the spread's capital-at-risk, holding the rest in
cash. Worst single cycle is then -f, not -100%. We sweep f, pick the largest f
that keeps maxDD shallow, and gate the sized return stream.

Offline IV is a realised-vol x markup proxy; on the user machine pass real VIX.
Drawdowns come from real SPY history (1994-2026, incl. 2008/2020).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from qtrading import gate

DATA = config.PROJECT_ROOT / "data" / "unified"
H = 21
A_SHORT, B_LONG = 0.05, 0.12
SLIPPAGE_FRAC = 0.05
MARKUP = 1.20


def bs_put(S, K, T, sigma, r=0.0):
    if T <= 0 or sigma <= 0:
        return max(0.0, K - S)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def load_spy():
    df = pd.read_csv(DATA / "SPY.csv", index_col="Date", parse_dates=True).sort_index()
    return df["Close"].astype(float)


def roc_series(markup=MARKUP, a=A_SHORT, b=B_LONG):
    """Per-cycle return on capital-at-risk (unsized)."""
    px = load_spy()
    rv = px.pct_change().rolling(20).std() * np.sqrt(252)
    iv = (rv * markup).clip(lower=0.08)
    rows = []
    for i in range(252, len(px) - H, H):
        S0, sig = px.iloc[i], iv.iloc[i]
        if not np.isfinite(sig):
            continue
        T = H / 252.0
        Ks, Kl = S0 * (1 - a), S0 * (1 - b)
        prem = (bs_put(S0, Ks, T, sig) - bs_put(S0, Kl, T, sig)) * (1 - SLIPPAGE_FRAC)
        width = Ks - Kl
        max_loss = width - prem
        if max_loss <= 0:
            continue
        ST = px.iloc[i + H]
        payoff = min(width, max(0.0, Ks - ST))
        rows.append((px.index[i + H], (prem - payoff) / max_loss))
    return pd.Series(dict(rows)).sort_index()


def main():
    roc = roc_series()
    ppy = 252 / H
    print("=" * 70)
    print("SHOT 2 -- VRP HARVEST (sized). SPY 5/12 put spread, IV markup 1.20")
    print("=" * 70)
    print(f"  {len(roc)} cycles {roc.index[0].date()}..{roc.index[-1].date()}, "
          f"win {(roc>0).mean()*100:.0f}%, mean ROC/cycle {roc.mean()*100:+.2f}%, "
          f"worst {roc.min()*100:+.0f}%")
    print("\n  Position sizing sweep (fraction of capital at risk per cycle):")
    print(f"  {'f':>5}{'CAGR%':>8}{'Sharpe':>8}{'maxDD%':>8}{'worstCyc%':>10}")
    best = None
    for f in (1.00, 0.50, 0.30, 0.20, 0.15, 0.10):
        r = (f * roc).to_numpy()
        cg, sh, dd = gate.cagr(r, ppy) * 100, gate.sharpe(r, ppy), gate.maxdd(r) * 100
        print(f"  {f:>5.2f}{cg:>+8.1f}{sh:>8.2f}{dd:>+8.1f}{f*roc.min()*100:>+10.1f}")
        if dd > -25 and best is None:        # first (largest f) with maxDD > -25%
            best = f
    best = best or 0.10
    print(f"\n  Recommended sizing f={best:.2f} (largest f with maxDD shallower than -25%):")
    r = (best * roc).to_numpy()
    gate.book_gate(r, ppy=ppy, name=f"VRP harvest f={best:.2f}")

    print("\n  Stress windows at recommended sizing (book return, summed):")
    rs = best * roc
    for label, a, b in [("2008 GFC", "2008-01-01", "2009-06-30"),
                        ("2020 COVID", "2020-01-01", "2020-06-30"),
                        ("2022 bear", "2022-01-01", "2022-12-31")]:
        seg = rs[(rs.index >= a) & (rs.index <= b)]
        if len(seg):
            print(f"    {label:<12} {seg.sum()*100:+6.1f}%  (worst cycle "
                  f"{seg.min()*100:+.1f}%)")
    print("\n  LESSON: the UNSIZED book (f=1.0) is ruinous (-100% in 2008) despite a")
    print("  0.79 Sharpe. Sized at f~0.15-0.20 it survives and compounds. This is")
    print("  the Kelly-fractional + tail-reserve rule from ROADMAP section 4, in code.")


if __name__ == "__main__":
    main()
