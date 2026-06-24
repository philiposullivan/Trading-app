"""
Systematic experiment battery. Each function prints a one-line result for the log.
Run individually, e.g.  python -c "import experiments as e; e.per_stock_live()"

Covers: per-stock specialised models, ensemble stacking, mean reversion, ARIMA,
GARCH sizing, pairs trading, sector momentum, and an improved-sentiment IC test.
FinBERT and options-IV are not runnable here (no internet / no data) and are
documented separately.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat
from qtrading import fnspid

warnings.filterwarnings("ignore")
LIVE_T = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM"]


def _live_ohlcv():
    raw = pd.read_csv(config.DATA_DIR / "live_prices_raw.csv", header=[0, 1], index_col=0)
    raw.index = pd.to_datetime(raw.index, errors="coerce")
    raw = raw[~raw.index.isna()]
    out = {}
    for t in LIVE_T:
        try:
            d = pd.DataFrame({"Open": raw[("Open", t)], "High": raw[("High", t)],
                              "Low": raw[("Low", t)], "Close": raw[("Close", t)],
                              "Volume": raw[("Volume", t)]}).apply(pd.to_numeric, errors="coerce").dropna()
            out[t] = d
        except KeyError:
            pass
    return out


def _quarter_stats(daily_ret):
    q = (1 + pd.Series(daily_ret).fillna(0)).cumprod()
    if len(daily_ret) < 2:
        return 0.0
    return (q.iloc[-1] - 1) * 100


# 1) PER-STOCK SPECIALISED MODELS, tested on live 2025/2026 -------------------
def per_stock_live(horizon=10, cost_bps=15):
    from sklearn.ensemble import HistGradientBoostingRegressor
    rt = 2 * cost_bps / 100.0
    live = _live_ohlcv()
    print(f"[per-stock] train per-ticker on FNSPID, test live 2025/26, h{horizon}, RTcost {rt:.2f}%")
    tot = []
    for t in LIVE_T:
        hist = fnspid.load_prices(t)
        if hist.empty or t not in live:
            continue
        di = feat.add_indicators(hist)
        cols = feat.TECH_FEATURE_COLUMNS
        X = di[cols].to_numpy(float)
        c = hist["Close"].to_numpy(float)
        fwd = np.full(len(c), np.nan)
        fwd[:-horizon] = (c[horizon:] / c[:-horizon] - 1) * 100
        ok = np.isfinite(X).all(1) & np.isfinite(fwd)
        m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=42)
        m.fit(X[ok], fwd[ok])
        ld = live[t]
        ldi = feat.add_indicators(ld)
        lX = ldi[cols].to_numpy(float)
        lc = ld["Close"].to_numpy(float)
        rets = []
        i = 50
        while i + horizon < len(ld):
            if np.isfinite(lX[i]).all():
                p = m.predict(lX[i].reshape(1, -1))[0]
                if p > rt:
                    rets.append((lc[i + horizon] / lc[i] - 1) * 100 - rt)
            i += horizon
        bh = (lc[-1] / lc[50] - 1) * 100 if len(lc) > 51 else 0
        ev = np.mean(rets) if rets else 0
        strat = np.sum(rets) if rets else 0  # non-overlapping, additive approx
        print(f"  {t:5s} live trades {len(rets):2d}  EV/trade {ev:+.2f}%  strat sum {strat:+.1f}%  buy&hold {bh:+.1f}%")
        tot.append(strat)
    print(f"  -> avg per-stock strat return over live window: {np.mean(tot) if tot else 0:+.1f}% "
          f"(quarter-ish). Buy&hold avg shown per line.")


# 2) MEAN REVERSION (oversold bounce) on live --------------------------------
def mean_reversion_live(rsi_buy=30, hold=5, cost_bps=15):
    rt = 2 * cost_bps / 100.0
    live = _live_ohlcv()
    print(f"[mean-reversion] RSI<{rsi_buy} -> buy, hold {hold}d, live 2025/26, RTcost {rt:.2f}%")
    allr = []
    for t, d in live.items():
        di = feat.add_indicators(d)
        rsi = di["rsi_14"].to_numpy(float)
        c = d["Close"].to_numpy(float)
        rets = []
        i = 20
        while i + hold < len(d):
            if np.isfinite(rsi[i]) and rsi[i] < rsi_buy:
                rets.append((c[i + hold] / c[i] - 1) * 100 - rt)
                i += hold
            else:
                i += 1
        allr += rets
        print(f"  {t:5s} signals {len(rets):2d}  avg {np.mean(rets) if rets else 0:+.2f}%")
    print(f"  -> all signals {len(allr)}, mean {np.mean(allr) if allr else 0:+.2f}%, "
          f"win {100*np.mean(np.array(allr)>0) if allr else 0:.0f}%")


# 5) ARIMA directional accuracy ----------------------------------------------
def arima_test(tickers=("AAPL", "KO", "XOM"), n_test=200):
    from statsmodels.tsa.arima.model import ARIMA
    print("[ARIMA] one-step return forecast, directional hit-rate (50% = no signal)")
    for t in tickers:
        h = fnspid.load_prices(t)
        if h.empty:
            continue
        r = h["Close"].pct_change().dropna().to_numpy()[-(n_test + 600):]
        train, hits, n = r[:-n_test], 0, 0
        try:
            model = ARIMA(train, order=(2, 0, 2)).fit()
            fc = model.forecast(steps=n_test)
        except Exception as e:
            print(f"  {t}: ARIMA failed {type(e).__name__}")
            continue
        actual = r[-n_test:]
        hit = np.mean(np.sign(fc) == np.sign(actual)) * 100
        corr = np.corrcoef(fc, actual)[0, 1]
        print(f"  {t:5s} directional hit {hit:.1f}%  corr(pred,actual) {corr:+.3f}")


# 6) PAIRS TRADING -----------------------------------------------------------
def pairs_test(pairs=(("KO", "PEP"), ("XOM", "CVX"), ("GS", "MS"), ("AAPL", "MSFT")),
               start="2018-01-01", end="2023-12-31", z=2.0, cost_bps=15):
    from statsmodels.tsa.stattools import coint
    print(f"[pairs] z-score spread, |z|>{z} enter, 0 exit, {start[:4]}-{end[:4]}")
    for a, b in pairs:
        da, db = fnspid.load_prices(a), fnspid.load_prices(b)
        if da.empty or db.empty:
            print(f"  {a}/{b}: missing"); continue
        ca = da.loc[(da.index >= start) & (da.index <= end), "Close"]
        cb = db.loc[(db.index >= start) & (db.index <= end), "Close"]
        df = pd.concat([ca, cb], axis=1).dropna()
        df.columns = ["a", "b"]
        if len(df) < 200:
            print(f"  {a}/{b}: short"); continue
        try:
            pval = coint(df["a"], df["b"])[1]
        except Exception:
            pval = 1.0
        beta = np.polyfit(df["b"], df["a"], 1)[0]
        spread = df["a"] - beta * df["b"]
        zsc = (spread - spread.rolling(30).mean()) / spread.rolling(30).std()
        pos = pd.Series(0.0, index=df.index)
        pos[zsc > z] = -1
        pos[zsc < -z] = 1
        pos[abs(zsc) < 0.5] = 0
        pos = pos.replace(0, np.nan).ffill().fillna(0).shift(1).fillna(0)
        spr_ret = spread.diff() / df["a"].shift(1)
        strat = (pos * spr_ret).dropna()
        sh = strat.mean() / strat.std() * np.sqrt(252) if strat.std() > 0 else 0
        tot = (1 + strat).prod() - 1
        print(f"  {a}/{b}: coint p={pval:.3f}  total {tot*100:+.1f}%  Sharpe {sh:.2f}")


# 7) SECTOR MOMENTUM ---------------------------------------------------------
SECTORS = {
    "tech": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "INTC", "AMD", "QCOM", "TXN", "IBM"],
    "health": ["JNJ", "UNH", "PFE", "MRK", "ABBV", "TMO", "ABT", "LLY", "BMY", "AMGN", "GILD"],
    "fin": ["JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "USB"],
    "energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO"],
    "staples": ["KO", "PEP", "PG", "WMT", "COST", "CL", "KMB", "MO", "MDLZ"],
    "indl": ["BA", "CAT", "GE", "HON", "UPS", "UNP", "MMM", "LMT", "RTX", "DE"],
}


def sector_momentum(start="2016-01-01", end="2023-12-31", lookback=120, top=2, cost_bps=10):
    print(f"[sector-momentum] hold top {top} sectors by {lookback}d momentum, monthly")
    sec_close = {}
    for s, ts in SECTORS.items():
        series = []
        for t in ts:
            d = fnspid.load_prices(t)
            if not d.empty:
                series.append(d["Close"].pct_change())
        if series:
            sec_close[s] = pd.concat(series, axis=1).mean(axis=1)
    rets = pd.DataFrame(sec_close).loc[start:end].dropna()
    eq = (1 + rets).cumprod()
    mom = eq.pct_change(lookback)
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    mom_m = mom.resample("ME").last()
    strat = []
    for dt in monthly.index[1:]:
        prev = mom_m.loc[:dt].iloc[-2] if len(mom_m.loc[:dt]) > 1 else None
        if prev is None:
            continue
        picks = prev.nlargest(top).index
        strat.append(monthly.loc[dt, picks].mean())
    strat = pd.Series(strat)
    spy = fnspid.load_prices("SPY")
    sc = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    spy_tot = (sc.iloc[-1] / sc.iloc[0] - 1) * 100
    tot = ((1 + strat).prod() - 1) * 100
    yrs = (pd.Timestamp(end) - pd.Timestamp(start)).days / 365
    print(f"  sector-rotation total {tot:+.1f}% (CAGR {((1+tot/100)**(1/yrs)-1)*100:+.1f}%)  "
          f"vs SPY {spy_tot:+.1f}% (CAGR {((1+spy_tot/100)**(1/yrs)-1)*100:+.1f}%)")


# 8) SECTOR MOMENTUM out-of-sample + parameter robustness --------------------
def sector_mom_oos(lookbacks=(60, 120, 180), tops=(1, 2, 3), cost_bps=10):
    print("[sector-mom OOS] IS 2016-2019 vs OOS 2020-2023, cost-aware, param robustness")
    secs = {}
    for s, ts in SECTORS.items():
        ser = [fnspid.load_prices(t)["Close"].pct_change() for t in ts if not fnspid.load_prices(t).empty]
        if ser:
            secs[s] = pd.concat(ser, axis=1).mean(axis=1)
    rets = pd.DataFrame(secs).dropna()
    spy = fnspid.load_prices("SPY")

    def win(a, b, lb, top):
        rr = rets.loc[a:b]
        eq = (1 + rets).cumprod()
        mom_m = eq.pct_change(lb).resample("ME").last()
        monthly = rr.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        c = cost_bps / 10000.0
        out = []
        for dt in monthly.index[1:]:
            mm = mom_m.loc[:dt]
            if len(mm) < 2:
                continue
            picks = mm.iloc[-2].nlargest(top).index
            out.append(monthly.loc[dt, picks].mean() - 2 * c)
        tot = ((1 + pd.Series(out)).prod() - 1) * 100
        sc = spy.loc[(spy.index >= a) & (spy.index <= b), "Close"]
        sp = (sc.iloc[-1] / sc.iloc[0] - 1) * 100 if len(sc) > 1 else 0
        return tot, sp

    for lb in lookbacks:
        for top in tops:
            tis, sis = win("2016-01-01", "2019-12-31", lb, top)
            tos, sos = win("2020-01-01", "2023-12-31", lb, top)
            print(f"  lb{lb} top{top}: IS {tis:+6.1f}% vs SPY {sis:+5.1f}% | "
                  f"OOS {tos:+6.1f}% vs SPY {sos:+5.1f}%")


# 9) GARCH volatility-target sizing ------------------------------------------
def garch_sizing(start="2014-01-01", end="2023-12-31", target_vol=0.15, cost_bps=2):
    from arch import arch_model
    from qtrading import volstrat
    spy = fnspid.load_prices("SPY")
    c = spy.loc[(spy.index >= start) & (spy.index <= end), "Close"]
    r = c.pct_change().dropna() * 100
    fvol = pd.Series(index=r.index, dtype=float)
    for i in range(400, len(r), 20):
        tr = r.iloc[:i]
        try:
            res = arch_model(tr, p=1, q=1, mean="Zero", vol="GARCH").fit(disp="off")
            fv = float(np.sqrt(res.forecast(horizon=20, reindex=False).variance.values[-1].mean()))
        except Exception:
            fv = float(tr.tail(20).std())
        fvol.iloc[i:i + 20] = fv
    fvol = (fvol.dropna() / 100) * np.sqrt(252)
    rr = r / 100
    print("[GARCH-sizing] SPY, target vol 15%")
    exp = (target_vol / fvol).clip(upper=1.5).shift(1).reindex(rr.index).fillna(0)
    volstrat._print("GARCH vol-target",
                    volstrat.metrics((exp * rr - exp.diff().abs().fillna(0) * (cost_bps / 10000)).dropna()))
    rv = rr.rolling(20).std() * np.sqrt(252)
    exp2 = (target_vol / rv).clip(upper=1.5).shift(1).fillna(0)
    volstrat._print("realized-vol target",
                    volstrat.metrics((exp2 * rr - exp2.diff().abs().fillna(0) * (cost_bps / 10000)).dropna()))
    volstrat._print("buy & hold", volstrat.metrics(rr))
