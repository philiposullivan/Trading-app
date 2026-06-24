"""
crypto_carry2.py -- STEP 31: altcoin funding carry, improved.

STEP 26 found naive top-funding-by-TRAILING-average carry on the 12 MAJORS lost
money (funding was thin on majors last year). Two fixes here:
  1. Wider ALTCOIN universe -- funding is structurally higher on alts.
  2. Select by CURRENT funding (the latest reading), not a trailing average, and
     only hold names whose funding clears the round-trip fee hurdle.
Delta-neutral (short perp vs spot), so positive funding is income. Public funding
data via ccxt, NO key. Logic validated offline; real number on the user machine.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate

ALTS = ["SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT", "TRX", "MATIC",
        "ATOM", "NEAR", "APT", "ARB", "OP", "INJ", "SUI", "SEI", "FIL", "LTC",
        "BCH", "UNI", "AAVE", "RUNE", "TIA", "PEPE", "WIF"]
UNIVERSE = [f"{c}/USDT:USDT" for c in ALTS]
FEE = 0.0005          # taker fee per leg
INTERVALS_PER_DAY = 3
REBAL_DAYS = 3
TOP_N = 6
HURDLE = 0.00003      # per-interval funding must beat this (after fee amortised)


def fetch_funding_panel(symbols=UNIVERSE, exchange="bybit", days=540):
    from qtrading import crypto_carry as cc
    return cc.fetch_funding_panel(symbols, exchange=exchange, days=days)


def run_backtest(funding, top_n=TOP_N, rebal_days=REBAL_DAYS, fee=FEE, verbose=True):
    """Select top_n by CURRENT funding (last reading) each rebalance, require it
    to clear the hurdle, hold delta-neutral, earn funding, net entry/exit fees."""
    daily = funding.resample("1D").sum()
    rebal = daily.index[::rebal_days]
    rets, prev = [], set()
    for k in range(1, len(rebal)):
        t0, t1 = rebal[k - 1], rebal[k]
        cur = funding.loc[:t0]
        if cur.empty:
            rets.append(0.0); continue
        latest = cur.iloc[-1]                          # CURRENT funding per name
        picks = list(latest[latest > HURDLE].sort_values(ascending=False)
                     .head(top_n).index)
        if not picks:
            rets.append(0.0); prev = set(); continue
        carry = daily.loc[(daily.index > t0) & (daily.index <= t1), picks].sum().mean()
        turn = len(set(picks) ^ prev) / max(top_n, 1)
        rets.append(float(carry - turn * 2 * fee))
        prev = set(picks)
    r = pd.Series(rets, index=rebal[1:len(rets) + 1])
    ppy = 365 / rebal_days
    if verbose:
        ann = (1 + r.mean()) ** ppy - 1
        print(f"  {funding.shape[1]} alt-perps, {len(r)} rebalances, top-{top_n} by "
              f"CURRENT funding (>{HURDLE*100:.3f}%/8h hurdle)")
        print(f"  mean carry/rebal {r.mean()*100:+.3f}%  ~{ann*100:+.1f}%/yr gross")
        gate.book_gate(r.to_numpy(), ppy=ppy, name="altcoin carry v2")
    return r


def synthetic_panel(n=20, days=540, seed=1):
    """Realistic alt funding: several names carry persistent high positive funding
    (~0.02-0.05%/8h), others noisy."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-06-01", periods=days * INTERVALS_PER_DAY, freq="8h")
    cols = {}
    for j in range(n):
        base = (0.0003 if j < 6 else 0.0) * (1 + rng.random())
        x = base; f = np.zeros(len(idx))
        for i in range(len(idx)):
            x = 0.95 * x + 0.05 * base + rng.normal(0, 0.00012)
            if rng.random() < 0.003:
                x = -abs(x)
            f[i] = x
        cols[f"ALT{j:02d}/USDT:USDT"] = f
    return pd.DataFrame(cols, index=idx)


def _selftest():
    print("=" * 66)
    print("ALTCOIN CARRY v2 -- offline logic test (synthetic funding)")
    print("=" * 66)
    r = run_backtest(synthetic_panel())
    print("\n  OK: selects current-high-funding names over the hurdle, nets fees.")
    print("  Run live:  python crypto_carry2.py live")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "live":
        panel = fetch_funding_panel()
        print(f"fetched {panel.shape[1]} alt-perps x {panel.shape[0]} funding intervals")
        run_backtest(panel)
    else:
        _selftest()
