"""
TASK 2 — Point-in-time universe (rectify survivorship bias in wide_universe.py).

Problem: `fnspid.liquid_universe(200)` ranks tickers by RECENT (2023) median
dollar volume. The top 200 are by definition survivors; their 2006-2023 backtest
is therefore inflated.

Fix: at each monthly rebalance date t, rank the universe by trailing ~60-day
dollar volume computed using ONLY data up to t, take the top N, require each
name to have >=1y of history before t. No forward information in the selection.

Then re-run the cross-sectional composite IC + top-N backtest on this
point-in-time universe. Report IC and Sharpe vs the biased version.

Caveats:
- FNSPID may not list truly delisted tickers, so delisting-bias may remain
  (can't fix without a delisting-date file). Point-in-time liquidity is the
  half we CAN fix.
- Per NEXT_STEPS.md: trust the IC over the backtest Sharpe.

Period: 2006-2023 (FNSPID archive). Same composite signal as wide_universe.py:
z(mom 12-1) + z(risk-adj mom 26w) - z(overnight 60d).
"""
from __future__ import annotations
import os
os.environ.setdefault('FNSPID_DIR', 'FNSPID')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import warnings
warnings.filterwarnings('ignore')

import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from qtrading import fnspid

START, END = "2006-01-01", "2023-12-31"
UNIVERSE_SIZE = 200       # top-N by trailing dollar volume
TOP_N = 50                # held long each month
MIN_HISTORY_DAYS = 252    # 1y of trading days required before inclusion
TRAILING_DV_WINDOW = 60   # 60 trading days for liquidity scoring
COST_BPS_MONTHLY = 10     # 10bps per turnover fraction


def _load_all_tickers(limit=None):
    """Load OHLCV for every FNSPID ticker once, into wide DataFrames.
    Returns (close_adj_df, open_raw_df, close_raw_df, volume_df).
    Memory: ~7,700 tickers x ~4,800 days x float64 ~= 1.5GB per frame; we cap
    at most-recent MIN_HISTORY_DAYS * 4 rows for any single ticker to limit
    memory, and only keep tickers with >=1500 rows in [START, END].
    """
    available = fnspid.available_tickers(limit=limit)
    print(f"[load] {len(available)} tickers available; loading...")
    clos, opn, craw, vol = {}, {}, {}, {}
    t0 = time.time()
    for n, t in enumerate(available):
        if n and n % 500 == 0:
            print(f"  loaded {n}/{len(available)} ({time.time()-t0:.1f}s elapsed)")
        try:
            c = fnspid.load_prices(t, adjusted=True)
            cr = fnspid.load_prices(t, adjusted=False)
        except Exception:
            continue
        if c.empty or cr.empty:
            continue
        # restrict to backtest window first; this proves the ticker traded then
        cwin = c.loc[(c.index >= START) & (c.index <= END)]
        crwin = cr.loc[(cr.index >= START) & (cr.index <= END)]
        if len(cwin) < MIN_HISTORY_DAYS:
            continue   # never had enough history in our window -> skip
        clos[t] = cwin["Close"]
        opn[t] = crwin["Open"]
        craw[t] = crwin["Close"]
        vol[t] = crwin["Volume"]
    print(f"[load] {len(clos)} tickers retained ({time.time()-t0:.1f}s)")
    return (pd.DataFrame(clos), pd.DataFrame(opn),
            pd.DataFrame(craw), pd.DataFrame(vol))


def _dollar_volume(close_raw, volume):
    """Daily dollar volume = raw close * raw volume."""
    return (close_raw * volume).astype(float)


def _point_in_time_universe(dv, eval_dates, universe_size=UNIVERSE_SIZE,
                             min_hist=MIN_HISTORY_DAYS,
                             trail=TRAILING_DV_WINDOW):
    """Return dict {eval_date: list[tickers]} ranked top-N by trailing DV
    computed only using data <= eval_date. Each ticker must have >=min_hist
    rows up to eval_date."""
    per_month = {}
    for d in eval_dates:
        # data slice strictly <= d
        past = dv.loc[:d]
        if past.empty:
            continue
        # min history filter: valid is a boolean Series indexed by ticker
        # (column), so select columns directly, not via the row index.
        valid = past.count() >= min_hist
        if not valid.any():
            continue
        past = past.loc[:, valid]
        if past.empty:
            continue
        # trailing window for liquidity
        window = past.iloc[-trail:] if len(past) >= trail else past
        score = window.median()
        # tickers with non-positive / NaN median DV -> NaN-score and dropped
        score = score[score > 0].dropna()
        if len(score) == 0:
            continue
        picks = list(score.sort_values(ascending=False).head(universe_size).index)
        per_month[d] = picks
    return per_month


def composite_signal_for_universe(close, open_raw, close_raw, members):
    """Compute composite signal ONLY over the union of PIT-universe tickers,
    then z-score cross-sectionally per month. Returns (signal DataFrame,
    monthly close DataFrame) restricted to months where >=30 tickers have data.

    The composite is identical to wide_universe.composite_signal, just computed
    on the union of tickers that EVER appear in the PIT universe (saves memory
    vs computing on 7700 tickers).
    """
    all_picks = sorted({t for picks in members.values() for t in picks})
    print(f"[signal] universe union has {len(all_picks)} tickers")
    close = close[all_picks]
    open_raw = open_raw[all_picks]
    close_raw = close_raw[all_picks]

    me = close.resample("ME").last()
    wk = close.resample("W-FRI").last().pct_change()
    on = (open_raw / close_raw.shift(1) - 1).rolling(60).sum().resample("ME").last()
    mom = me.shift(1) / me.shift(12) - 1
    tstat = (wk.rolling(26).mean() / wk.rolling(26).std() * np.sqrt(26)).resample("ME").last()

    def z(d):
        return d.sub(d.mean(axis=1), axis=0).div(d.std(axis=1).replace(0, np.nan), axis=0)
    return z(mom) + z(tstat) - z(on), me


def cross_sectional_ic(signal, fwd, members, min_n=30):
    """IC computed only over the PIT members at each month."""
    ics = []
    n_per_month = []
    for m in signal.index.intersection(fwd.index):
        if m not in members:
            continue
        picks = members[m]
        s = signal.loc[m].reindex(picks).dropna()
        f = fwd.loc[m].reindex(s.index).dropna()
        if len(f) < min_n:
            continue
        ic, _ = spearmanr(s.reindex(f.index), f)
        if np.isfinite(ic):
            ics.append(ic)
            n_per_month.append(len(f))
    if len(ics) < 24:
        return None
    m = float(np.mean(ics))
    sd = float(np.std(ics))
    return {"mean_ic": m, "ir": m / sd * np.sqrt(len(ics)) if sd > 0 else 0,
            "n_months": len(ics), "mean_universe": float(np.mean(n_per_month))}


def backtest_top_n_pit(close, sig, me, members, top=TOP_N,
                       monthly_cost=COST_BPS_MONTHLY, crash_filter=True,
                       clip_monthly_ret=0.50):
    """Long top-N names each month from the PIT members, equal weight, 10bps
    per turnover fraction, SPY 200d trend crash filter.

    clip_monthly_ret: cap any single ticker's monthly return at ±|clip| (default
    ±50%). FNSPID has data errors near delistings/reverse-splits that produce
    absurd prints (e.g. +4000%/month from a near-zero price staging). Without
    clipping these contaminate both the mean and the cumulative product.
    """
    mret = me.pct_change()
    if clip_monthly_ret is not None:
        # Winsorise per-cell so no single name's +/-X-thousand-% move dominates
        # the equal-weighted monthly return.
        lo, hi = -abs(clip_monthly_ret), abs(clip_monthly_ret)
        mret = mret.clip(lower=lo, upper=hi)
    spy = fnspid.load_prices("SPY", adjusted=True)
    spc = spy.loc[(spy.index >= START) & (spy.index <= END), "Close"]
    spm = spc.resample("ME").last()
    sma = spc.rolling(200).mean().resample("ME").last()
    c = monthly_cost / 10000.0
    rr, prev, sizes = [], set(), []
    for i in range(1, len(me)):
        m = me.index[i]
        picks_pool = members.get(me.index[i - 1], [])
        if (crash_filter and pd.notna(sma.iloc[i - 1])
                and spm.iloc[i - 1] < sma.iloc[i - 1]):
            picks = []
        else:
            s = sig.iloc[i - 1].reindex(picks_pool).dropna()
            picks = list(s.sort_values(ascending=False).head(top).index)
        ret = mret.iloc[i][picks].mean() if picks else 0.0
        ret -= len(set(picks) ^ prev) / max(top, 1) * c
        prev = set(picks)
        rr.append(ret)
        sizes.append(len(picks))
    r = pd.Series(rr, index=me.index[1:]).dropna()
    eq = (1 + r).cumprod()
    q = (1 + r).rolling(3).apply(np.prod, raw=True) - 1
    sh = (r.mean() * 12) / (r.std() * np.sqrt(12)) if r.std() > 0 else 0
    dd = (eq / eq.cummax() - 1).min()
    return {"cagr": (eq.iloc[-1]**(12/len(r))-1)*100, "sharpe": sh,
            "maxdd": dd*100, "avg_q": q.mean()*100, "median_q": q.median()*100,
            "best_q": q.max()*100, "worst_q": q.min()*100,
            "pct_q_ge10": (q >= 0.10).mean() * 100,
            "mean_holdings": float(np.mean(sizes))}


def run():
    print("=" * 70)
    print("WIDE UNIVERSE — POINT-IN-TIME (de-biased)")
    print(f"  Period {START} to {END}, top-{UNIVERSE_SIZE} by trailing DV, "
          f"min history {MIN_HISTORY_DAYS}d, top-{TOP_N} long")
    print("=" * 70)

    close, opens, closeraw, volume = _load_all_tickers()
    dv = _dollar_volume(closeraw, volume)

    # Eval dates = month-ends within the backtest window
    eval_idx = pd.date_range(START, END, freq="ME")
    members = _point_in_time_universe(dv, eval_idx, UNIVERSE_SIZE,
                                       MIN_HISTORY_DAYS, TRAILING_DV_WINDOW)
    print(f"[universe] {len(members)} rebalance months, "
          f"avg members={float(np.mean([len(m) for m in members.values()])):.0f}")

    sig, me = composite_signal_for_universe(close, opens, closeraw, members)
    fwd = me.pct_change().shift(-1)

    print("\n--- Cross-sectional IC of composite on PIT universe ---")
    out = cross_sectional_ic(sig, fwd, members, min_n=30)
    if out:
        print(f"  Mean IC: {out['mean_ic']:+.4f}   IR: {out['ir']:+.2f}   "
              f"n_months: {out['n_months']}   mean_universe: {out['mean_universe']:.0f}")
        print(f"  (Biased wide_universe version: IC +0.0225 / IR +1.69)")
    else:
        print("  Insufficient months with >=30 valid picks; IC not computed.")

    print(f"\n--- Top-{TOP_N} long-only backtest (crash filter on, 10bps) ---")
    bt = backtest_top_n_pit(close, sig, me, members, top=TOP_N,
                             monthly_cost=COST_BPS_MONTHLY, crash_filter=True)

    # Diagnostic: top explosions BEFORE clipping, for transparency.
    mret_raw = me.pct_change()
    exploded = mret_raw.abs().max().sort_values(ascending=False).head(8)
    print("  Worst single-month returns (raw, pre-clip) per ticker:")
    for tk, val in exploded.items():
        dt = mret_raw.index[mret_raw[tk].abs().argmax()]
        print(f"    {tk}: {val*100:+.1f}% on {dt.date()}")
    print(f"  CAGR: {bt['cagr']:+.1f}%  Sharpe: {bt['sharpe']:.2f}  "
          f"maxDD: {bt['maxdd']:.1f}%")
    print(f"  Quarter: mean {bt['avg_q']:+.2f}% median {bt['median_q']:+.2f}% "
          f"best {bt['best_q']:+.2f}% worst {bt['worst_q']:+.2f}% "
          f"%>=10%: {bt['pct_q_ge10']:.0f}%")
    print(f"  Mean holdings per month: {bt['mean_holdings']:.0f}")
    print("\n  (Biased wide_universe: IC +0.0225 / Sharpe 1.15 / CAGR +12.7% / maxDD -20.7%)")
    print("   If Sharpe collapses here, the original 1.15 was survivorship inflation.")

    return out, bt


if __name__ == "__main__":
    run()
