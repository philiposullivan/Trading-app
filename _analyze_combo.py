"""Honest verification from cached predictions (data/_preds_h{H}.parquet)."""
import numpy as np, pandas as pd, pickle
import combined_oos as C

RNG = np.random.default_rng(7)
RT = 0.30  # round-trip % at 15bps/side


def book(te, thr, horizon, rf, regime, cost_rt=RT, want_names=False):
    spy = C.load_adj("SPY")
    ma200 = spy["Close"].rolling(200).mean()
    dates = np.sort(te["date"].unique())[::horizon]
    rets, names = [], {}
    for d in dates:
        d = pd.Timestamp(d)
        if regime and len(spy.loc[:d]) >= 200 and \
           spy.loc[:d, "Close"].iloc[-1] < ma200.loc[:d].iloc[-1]:
            rets.append(0.0); continue
        snap = te[te["date"] == d]
        picks = snap[snap["pred"] > cost_rt]
        if rf:
            picks = picks[picks["prob"] >= thr]
        if len(picks):
            realized = picks["fwd_ret"].to_numpy() - cost_rt
            rets.append(float(realized.mean()) / 100.0)
            if want_names:
                for tk, rr in zip(picks["ticker"], realized):
                    names[tk] = names.get(tk, 0.0) + rr / len(picks)
        else:
            rets.append(0.0)
    r = np.asarray(rets)
    return (r, names) if want_names else r


def ann_sharpe(r, h):
    sd = r.std(ddof=1)
    return r.mean() / sd * np.sqrt(252 / h) if sd > 0 else 0.0


def boot_ci(r, h, n=3000):
    if len(r) < 3:
        return (0.0, 0.0)
    arr = np.array([ann_sharpe(r[RNG.integers(0, len(r), len(r))], h) for _ in range(n)])
    return float(np.quantile(arr, 0.05)), float(np.quantile(arr, 0.95))


def load(h):
    te = pd.read_parquet(f"data/_preds_h{h}.parquet")
    thr = pickle.load(open(f"data/_thr_h{h}.pkl", "rb"))
    return te, thr


# SPY benchmark
spy = C.load_adj("SPY")
s = spy.loc[(spy.index >= C.TEST_START) & (spy.index <= C.TEST_END), "Close"]
spy_daily = s.pct_change().dropna()
spy_sharpe = spy_daily.mean() / spy_daily.std(ddof=1) * np.sqrt(252)
print(f"SPY Sharpe (ann) = {spy_sharpe:.2f}\n")

# A. bootstrap CI at headline config
print("=" * 72)
print("A. BOOTSTRAP 90% CI of annualized Sharpe (h=10, rf_q=0.90)")
print("=" * 72)
te, thr = load(10)
variants = {"baseline_EV": (False, False), "RF_filter": (True, False),
            "regime_gate": (False, True), "RF+regime": (True, True)}
for name, (rf, rg) in variants.items():
    r = book(te, thr[0.90], 10, rf, rg)
    lo, hi = boot_ci(r, 10)
    sr = ann_sharpe(r, 10)
    flag = "  <-- CI straddles SPY (no significant edge)" if lo <= spy_sharpe <= hi else ""
    print(f"  {name:<13} Sharpe {sr:5.2f}  90% CI [{lo:5.2f},{hi:5.2f}]  n={len(r)}{flag}")

# B. robustness grid for RF+regime
print("\n" + "=" * 72)
print("B. ROBUSTNESS: RF+regime across horizon x rf_quantile")
print("=" * 72)
print(f"{'horizon':>8}{'rf_q':>7}{'CAGR%':>9}{'Sharpe':>8}{'maxDD%':>9}")
for h in (5, 10, 15):
    teh, thrh = load(h)
    for q in (0.80, 0.90, 0.95):
        r = book(teh, thrh[q], h, True, True)
        m = C.metrics(r, horizon=h)
        print(f"{h:>8}{q:>7.2f}{m['cagr']:>+9.1f}{m['sharpe']:>8.2f}{m['maxdd']:>+9.1f}")

# C. concentration + cost sensitivity at headline
print("\n" + "=" * 72)
print("C. CONCENTRATION + COST (RF+regime, h=10, rf_q=0.90)")
print("=" * 72)
te, thr = load(10)
r, names = book(te, thr[0.90], 10, True, True, want_names=True)
tot = sum(names.values())
top = sorted(names.items(), key=lambda kv: kv[1], reverse=True)
print(f"  distinct names ever held: {len(names)}")
print(f"  top contributors (avg per-rebalance contribution, summed):")
for tk, v in top[:6]:
    print(f"    {tk:<6} {v*100:+6.1f}   ({(v/tot*100 if tot else 0):5.1f}% of total)")
bottom = top[-3:]
print(f"  worst contributors:")
for tk, v in bottom:
    print(f"    {tk:<6} {v*100:+6.1f}")
print("\n  Cost sensitivity:")
for cb in (15, 25, 35):
    rr = book(te, thr[0.90], 10, True, True, cost_rt=2 * cb / 100.0)
    m = C.metrics(rr, horizon=10)
    print(f"    {cb} bps/side -> CAGR {m['cagr']:+.1f}%  Sharpe {m['sharpe']:.2f}  maxDD {m['maxdd']:+.1f}%")

# D. how many rebalances actually carry the book (in-cash fraction)
print("\n" + "=" * 72)
print("D. ACTIVITY (RF+regime, h=10, rf_q=0.90)")
print("=" * 72)
r = book(te, thr[0.90], 10, True, True)
incash = (r == 0.0).mean() * 100
print(f"  rebalance periods total : {len(r)}")
print(f"  periods fully in cash   : {incash:.0f}%")
print(f"  best single period      : {r.max()*100:+.1f}%")
print(f"  worst single period     : {r.min()*100:+.1f}%")
print("\nDone.")
