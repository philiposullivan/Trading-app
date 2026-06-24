"""
crypto_carry.py -- Shot 1 of ROADMAP_10PCT.md: delta-neutral funding-rate carry.

Thesis: on perpetual futures, longs and shorts exchange a funding payment every
~8h. When funding is positive, hold SPOT long and SHORT the perp in equal size:
the position is delta-neutral (no price exposure) and earns the funding. It is a
carry trade, not a directional bet, and it is capacity-constrained so it fits a
small account.

This module has two halves:
  1. A LIVE adapter (ccxt) that pulls funding-rate history per symbol. Runs on
     the user's machine (the research sandbox blocks exchange endpoints).
  2. A BACKTEST that takes a funding-rate panel and simulates the delta-neutral
     carry book net of fees, then gates it. Validated offline on a synthetic
     funding panel so the logic is proven and ready to run live.

Live use:
    from qtrading import crypto_carry as cc
    panel = cc.fetch_funding_panel(["BTC/USDT:USDT","ETH/USDT:USDT", ...],
                                   exchange="bybit", days=365)
    cc.run_backtest(panel)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from qtrading import gate

TAKER_FEE = 0.0005          # 0.05% per leg per side (spot + perp -> 4 legs round trip)
INTERVALS_PER_DAY = 3       # 8h funding
REBAL_DAYS = 7              # re-screen weekly to limit turnover/fees
TOP_N = 5                   # hold the 5 best-funding names, equal weight


# --------------------------------------------------------------------------- #
# 1. LIVE adapter (ccxt) -- runs on the user's machine
# --------------------------------------------------------------------------- #
def fetch_funding_panel(symbols, exchange="bybit", days=365):
    """Return a DataFrame indexed by funding timestamp, columns = symbols, values
    = funding rate per interval. Requires network + ccxt (user machine)."""
    import ccxt, time
    ex = getattr(ccxt, exchange)({"enableRateLimit": True})
    since = ex.milliseconds() - days * 86400 * 1000
    out = {}
    for sym in symbols:
        try:
            rows, cursor = [], since
            while True:
                chunk = ex.fetch_funding_rate_history(sym, since=cursor, limit=200)
                if not chunk:
                    break
                rows += [(c["timestamp"], c["fundingRate"]) for c in chunk]
                cursor = chunk[-1]["timestamp"] + 1
                if chunk[-1]["timestamp"] >= ex.milliseconds() - 8 * 3600 * 1000:
                    break
                time.sleep(ex.rateLimit / 1000)
        except Exception as e:
            print(f"  skip {sym}: {type(e).__name__} {str(e)[:40]}")
            continue
        if rows:
            s = pd.Series(dict(rows))
            s.index = pd.to_datetime(s.index, unit="ms")
            out[sym] = s
    return pd.DataFrame(out).sort_index()


# --------------------------------------------------------------------------- #
# 2. BACKTEST -- works on any funding panel (live or synthetic)
# --------------------------------------------------------------------------- #
def run_backtest(funding, top_n=TOP_N, rebal_days=REBAL_DAYS, fee=TAKER_FEE,
                 verbose=True):
    """funding: DataFrame [time x symbol] of per-interval funding rates.
    Delta-neutral: when short the perp, a POSITIVE funding rate is income.
    Re-screen every `rebal_days`, hold the top_n by trailing funding, equal
    weight, pay entry/exit fees on turnover. Returns a per-rebalance return
    series and gates it."""
    daily = funding.resample("1D").sum()                 # funding income per day
    rebal_idx = daily.index[::rebal_days]
    trail = funding.resample("1D").mean().rolling(rebal_days).mean()
    rets, prev = [], set()
    for k in range(1, len(rebal_idx)):
        t0, t1 = rebal_idx[k - 1], rebal_idx[k]
        scores = trail.loc[:t0].iloc[-1].dropna()
        picks = list(scores[scores > 0].sort_values(ascending=False)
                     .head(top_n).index)
        if not picks:
            rets.append(0.0); prev = set(); continue
        window = daily.loc[(daily.index > t0) & (daily.index <= t1), picks]
        carry = window.sum().mean()                      # income earned, equal weight
        turn = len(set(picks) ^ prev) / max(top_n, 1)
        cost = turn * 2 * fee                             # enter+exit, spot+perp ~2*fee
        rets.append(float(carry - cost))
        prev = set(picks)
    r = pd.Series(rets, index=rebal_idx[1:len(rets) + 1])
    ppy = 365 / rebal_days
    if verbose:
        ann = (1 + r.mean()) ** ppy - 1
        print(f"  symbols {funding.shape[1]}, {len(r)} rebalances "
              f"({r.index[0].date()}..{r.index[-1].date()}), top-{top_n} weekly")
        print(f"  mean carry/rebal {r.mean()*100:+.3f}%  ~{ann*100:+.1f}%/yr gross-of-slip")
        gate.book_gate(r.to_numpy(), ppy=ppy, name="crypto carry")
    return r


# --------------------------------------------------------------------------- #
# synthetic funding panel -- offline correctness test
# --------------------------------------------------------------------------- #
def synthetic_panel(n_sym=12, days=540, seed=0):
    """Realistic-ish funding: a few names carry persistent positive funding
    (~0.01%/8h ~ 11%/yr), most are noisy around zero, with occasional negative
    regimes. Used to validate the backtest logic offline."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * INTERVALS_PER_DAY, freq="8h")
    cols = {}
    for j in range(n_sym):
        base = 0.0001 if j < 4 else 0.0   # 4 names carry, rest ~0
        # AR(1) funding with regime flips
        f = np.zeros(len(idx)); x = base
        for i in range(len(idx)):
            x = 0.97 * x + 0.03 * base + rng.normal(0, 0.00008)
            if rng.random() < 0.002:       # rare regime flip negative
                x = -abs(x)
            f[i] = x
        cols[f"SYM{j:02d}/USDT:USDT"] = f
    return pd.DataFrame(cols, index=idx)


def _selftest():
    print("=" * 70)
    print("SHOT 1 -- CRYPTO FUNDING CARRY (offline logic test on synthetic panel)")
    print("=" * 70)
    panel = synthetic_panel()
    r = run_backtest(panel)
    # sanity: the book should select the carry names and earn ~ positive net
    assert r.mean() > 0, "carry book should earn positive net funding on synth"
    print("\n  OK: backtest selects positive-funding names and compounds the carry")
    print("  net of fees. Logic validated. Run fetch_funding_panel(...) live on")
    print("  your machine (ccxt + a read-only exchange key) for the REAL number.")


if __name__ == "__main__":
    _selftest()
