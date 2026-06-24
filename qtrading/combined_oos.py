from qtrading import config
"""
STEP 17 -- the last two genuinely-untested combos, measured honestly OOS.

Self-contained (does NOT import panel.py / model_registry.py, which are both
corrupted/truncated in the working tree). Reuses the validated feature logic
from features.py and reads the cached, split-adjusted unified price CSVs in
data/unified/ directly (no network, no yfinance refresh).

Combos under test (both flagged as untested in STEP 15 "NEXT"):
  (1) RF-FILTER : take an EV-directional pick only when a *separate* HGB
      classifier also rates the name a high-probability top-tercile performer
      (prob >= a threshold calibrated on the TRAIN distribution only).
  (2) REGIME-GATE : hold cash on any rebalance where SPY closes below its
      200-day moving average (the textbook crash filter).
  (3) BOTH       : RF-filter AND regime-gate together.

Protocol: train once on bars <= 2021-12-31, test untouched on 2022-01..2026-06.
Round-trip cost 0.30% (15 bps/side). Everything reported vs SPY buy-and-hold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from qtrading import features as feat  # intact module: add_indicators()

DATA = config.PROJECT_ROOT / "data" / "unified"
CUTOFF = pd.Timestamp("2021-12-31")
TEST_START = pd.Timestamp("2022-01-01")
TEST_END = pd.Timestamp("2026-12-31")
HORIZON = 10            # trading days between rebalances / fwd-return window
COST_BPS = 15          # per side; round-trip = 0.30%
RT = 2 * COST_BPS / 100.0

UNIVERSE = [
    'AAPL','MSFT','NVDA','GOOGL','AMZN','META','AVGO','ORCL','CRM','ADBE','CSCO',
    'INTC','AMD','QCOM','TXN','IBM','NOW','INTU','KO','PEP','PG','WMT','MCD',
    'COST','HD','NKE','SBUX','TGT','LOW','DIS','CL','KMB','JNJ','UNH','PFE','MRK',
    'ABBV','TMO','ABT','LLY','BMY','AMGN','GILD','CVS','JPM','BAC','WFC','GS','MS',
    'C','AXP','BLK','SCHW','USB','XOM','CVX','COP','SLB','EOG','PSX','LIN','FCX',
    'NEM','SO','DUK','BA','CAT','GE','HON','UPS','UNP','MMM','LMT','RTX','DE','T',
    'VZ','CMCSA','NFLX','TSLA','COIN','PLTR','SHOP','UBER','ABNB',
]

TS_FEATURES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d", "volatility_20d", "rsi_14",
    "dist_from_ma10_pct", "dist_from_ma20_pct", "dist_from_ma50_pct",
    "volume_ratio", "gap_count_5d", "range_5d",
]
XS_FEATURES = [
    "xs_ret5_rank", "xs_ret20_rank", "xs_ret60_rank", "xs_vol_rank",
    "xs_volume_rank", "xs_rsi_rank", "xs_ret5_excess",
]
FEATURES = TS_FEATURES + XS_FEATURES


def load_adj(ticker: str) -> pd.DataFrame:
    """Read cached unified CSV, return split+dividend adjusted OHLCV (no net)."""
    p = DATA / f"{ticker}.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    if "AdjClose" in df.columns and "Close" in df.columns:
        factor = df["AdjClose"] / df["Close"]
        for c in ["Open", "High", "Low"]:
            if c in df.columns:
                df[c] = df[c] * factor
        df["Close"] = df["AdjClose"]
        df = df.drop(columns=["AdjClose"])
    return df[~df.index.duplicated(keep="last")]


def per_ticker(df: pd.DataFrame) -> pd.DataFrame:
    di = feat.add_indicators(df)
    c = df["Close"].astype(float)
    di["ret_60d"] = c.pct_change(60) * 100
    di["range_5d"] = (df["High"].rolling(5).max() / df["Low"].rolling(5).min() - 1) * 100
    return di


def build_panel(tickers, horizon=HORIZON):
    frames = []
    for t in tickers:
        df = load_adj(t)
        if df.empty or len(df) < 130:
            continue
        di = per_ticker(df)
        close = df["Close"].to_numpy(float)
        fwd = np.full(len(df), np.nan)
        if len(df) > horizon:
            fwd[:-horizon] = (close[horizon:] / close[:-horizon] - 1) * 100
        sub = pd.DataFrame({"date": df.index, "ticker": t, "fwd_ret": fwd})
        for col in TS_FEATURES:
            sub[col] = di[col].to_numpy(float) if col in di.columns else np.nan
        frames.append(sub)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.dropna(subset=TS_FEATURES)

    g = panel.groupby("date")
    panel["xs_ret5_rank"] = g["ret_5d"].rank(pct=True)
    panel["xs_ret20_rank"] = g["ret_20d"].rank(pct=True)
    panel["xs_ret60_rank"] = g["ret_60d"].rank(pct=True)
    panel["xs_vol_rank"] = g["volatility_20d"].rank(pct=True)
    panel["xs_volume_rank"] = g["volume_ratio"].rank(pct=True)
    panel["xs_rsi_rank"] = g["rsi_14"].rank(pct=True)
    panel["xs_ret5_excess"] = panel["ret_5d"] - g["ret_5d"].transform("mean")

    cnt = panel.groupby("date")["ticker"].transform("count")
    panel = panel[cnt >= 15].copy()

    # cross-sectional relative target: top tercile of forward return = 1
    lab = panel.dropna(subset=["fwd_ret"]).copy()
    gg = lab.groupby("date")["fwd_ret"]
    hi = gg.transform(lambda s: s.quantile(2 / 3))
    panel["top_tercile"] = np.nan
    panel.loc[lab.index, "top_tercile"] = (lab["fwd_ret"] >= hi).astype(float)
    return panel


def hgb_reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05,
        max_iter=300, l2_regularization=1.0, random_state=42)


def hgb_clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05,
        max_iter=300, l2_regularization=1.0, random_state=42)


def maxdd(curve):
    peak, mdd = -1e18, 0.0
    for v in curve:
        peak = max(peak, v)
        mdd = min(mdd, v / peak - 1)
    return mdd * 100


def metrics(per_period_ret, horizon=HORIZON):
    """per_period_ret: list of decimal returns, one per rebalance."""
    r = np.asarray(per_period_ret, float)
    if len(r) == 0:
        return dict(total=0.0, cagr=0.0, sharpe=0.0, maxdd=0.0, n=0)
    curve = np.cumprod(1 + r)
    total = (curve[-1] - 1) * 100
    ppy = 252 / horizon
    years = len(r) / ppy
    cagr = (curve[-1] ** (1 / years) - 1) * 100 if years > 0 else 0.0
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    sharpe = (r.mean() / sd) * np.sqrt(ppy) if sd > 0 else 0.0
    return dict(total=total, cagr=cagr, sharpe=sharpe, maxdd=maxdd(curve), n=len(r))


def main():
    print("Building panel from cached adjusted prices ...", flush=True)
    panel = build_panel(UNIVERSE)
    panel = panel.dropna(subset=FEATURES)
    print(f"  panel rows={len(panel)}  tickers={panel.ticker.nunique()}  "
          f"dates={panel.date.nunique()}", flush=True)

    tr = panel[panel["date"] <= CUTOFF].dropna(subset=["fwd_ret"])
    te = panel[(panel["date"] >= TEST_START) & (panel["date"] <= TEST_END)].copy()
    tr = tr.iloc[::2]  # train_step=2, matches ev_strategy.run_oos
    print(f"  train rows={len(tr)} (<= {CUTOFF.date()})  "
          f"test rows={len(te)} ({TEST_START.date()}..{TEST_END.date()})", flush=True)

    # --- models, trained on TRAIN only -----------------------------------
    reg = hgb_reg().fit(tr[FEATURES], tr["fwd_ret"])
    clf_tr = tr.dropna(subset=["top_tercile"])
    clf = hgb_clf().fit(clf_tr[FEATURES], clf_tr["top_tercile"].astype(int))

    # RF-filter threshold: top-decile of TRAIN classifier probabilities only
    tr_prob = clf.predict_proba(clf_tr[FEATURES])[:, 1]
    rf_thresh = float(np.quantile(tr_prob, 0.90))
    print(f"  RF-filter threshold (train top-decile prob) = {rf_thresh:.3f}", flush=True)

    te = te.assign(
        pred=reg.predict(te[FEATURES]),
        prob=clf.predict_proba(te[FEATURES])[:, 1],
    ).dropna(subset=["fwd_ret", "pred", "prob"])

    # --- SPY series for regime gate + benchmark --------------------------
    spy = load_adj("SPY")
    spy_ma200 = spy["Close"].rolling(200).mean()

    # --- run the book under each variant ---------------------------------
    dates = np.sort(te["date"].unique())[::HORIZON]
    variants = {
        "baseline_EV":   dict(rf=False, regime=False),
        "RF_filter":     dict(rf=True,  regime=False),
        "regime_gate":   dict(rf=False, regime=True),
        "RF+regime":     dict(rf=True,  regime=True),
    }
    out = {}
    for name, cfg in variants.items():
        rets, ntr, npos = [], 0, []
        for d in dates:
            d = pd.Timestamp(d)
            # regime gate: flat if SPY below its 200d MA on this date
            if cfg["regime"]:
                sub = spy.loc[:d]
                if len(sub) >= 200:
                    if sub["Close"].iloc[-1] < spy_ma200.loc[:d].iloc[-1]:
                        rets.append(0.0)      # in cash this period
                        npos.append(0)
                        continue
            snap = te[te["date"] == d]
            picks = snap[snap["pred"] > RT]               # positive-EV filter
            if cfg["rf"]:
                picks = picks[picks["prob"] >= rf_thresh]  # AND high RF prob
            if len(picks):
                realized = picks["fwd_ret"].to_numpy() - RT
                rets.append(float(realized.mean()) / 100.0)
                ntr += len(picks)
                npos.append(len(picks))
            else:
                rets.append(0.0)
                npos.append(0)
        m = metrics(rets)
        m["trades"] = ntr
        m["avg_pos"] = float(np.mean(npos)) if npos else 0.0
        # per-year
        yr = {}
        for d, r in zip(dates, rets):
            y = pd.Timestamp(d).year
            yr[y] = yr.get(y, 1.0) * (1 + r)
        m["per_year"] = {int(y): (v - 1) * 100 for y, v in yr.items()}
        out[name] = m

    # --- SPY benchmark over the same window ------------------------------
    s = spy.loc[(spy.index >= TEST_START) & (spy.index <= TEST_END), "Close"]
    spy_total = (s.iloc[-1] / s.iloc[0] - 1) * 100
    spy_daily = s.pct_change().dropna()
    spy_sharpe = (spy_daily.mean() / spy_daily.std(ddof=1)) * np.sqrt(252)
    spy_curve = (s / s.iloc[0]).to_numpy()
    spy_yr = {}
    for y in range(TEST_START.year, TEST_END.year + 1):
        ss = s[(s.index >= f"{y}-01-01") & (s.index <= f"{y}-12-31")]
        if len(ss) > 1:
            spy_yr[y] = (ss.iloc[-1] / ss.iloc[0] - 1) * 100

    # --- report ----------------------------------------------------------
    print("\n" + "=" * 74)
    print(f"OOS 2022-01..2026-06  |  horizon {HORIZON}d  |  round-trip cost {RT:.2f}%")
    print("=" * 74)
    hdr = f"{'variant':<14}{'total%':>9}{'CAGR%':>8}{'Sharpe':>8}{'maxDD%':>9}{'trades':>8}{'avgPos':>8}"
    print(hdr)
    for name, m in out.items():
        print(f"{name:<14}{m['total']:>+9.1f}{m['cagr']:>+8.1f}{m['sharpe']:>8.2f}"
              f"{m['maxdd']:>+9.1f}{m['trades']:>8d}{m['avg_pos']:>8.1f}")
    print(f"{'SPY B&H':<14}{spy_total:>+9.1f}{'':>8}{spy_sharpe:>8.2f}"
          f"{maxdd(spy_curve):>+9.1f}{'':>8}{'':>8}")

    print("\nPer-year returns (%):")
    yrs = sorted(spy_yr)
    print(f"{'variant':<14}" + "".join(f"{y:>9}" for y in yrs))
    for name, m in out.items():
        print(f"{name:<14}" + "".join(f"{m['per_year'].get(y, 0.0):>+9.1f}" for y in yrs))
    print(f"{'SPY B&H':<14}" + "".join(f"{spy_yr.get(y, 0.0):>+9.1f}" for y in yrs))

    # avg quarterly return for the best risk-adjusted variant
    print("\nQuarterly read (for the 10%/qtr bar):")
    for name, m in out.items():
        ppq = 252 / HORIZON / 4
        qmean = m["cagr"] / 4 if m["cagr"] else 0.0  # rough geometric per-qtr
        # better: derive per-quarter from annualized cagr
        per_q = ((1 + m["cagr"] / 100) ** 0.25 - 1) * 100
        print(f"  {name:<14} ~{per_q:+.2f}%/qtr  (Sharpe {m['sharpe']:.2f}, maxDD {m['maxdd']:+.1f}%)")
    per_q_spy = None
    print("\nDone.")
    return out


if __name__ == "__main__":
    main()
