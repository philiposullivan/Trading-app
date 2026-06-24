from qtrading import config
"""
fundamentals_book.py -- STEP 34 (shot 5): quality/value cross-section, self-
contained (no pead_pilot import). Free AV INCOME_STATEMENT + BALANCE_SHEET ->
Novy-Marx gross profitability (gross profit / total assets) + ROE, PIT-lagged by
the filing delay, rank-IC gated. Fetch on the user machine; logic validated here.

Run:  python fundamentals_book.py fetch | ic | test
"""
from __future__ import annotations
import os, sys, json, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate

ROOT = config.PROJECT_ROOT
UNI = ROOT / "data" / "unified"
FCACHE = ROOT / "data" / "fundamentals"
FCACHE.mkdir(parents=True, exist_ok=True)
FILING_LAG_DAYS = 75

DEFAULT_UNIVERSE = [
    'AAPL','MSFT','NVDA','GOOGL','AMZN','META','AVGO','ORCL','CRM','ADBE','CSCO',
    'INTC','AMD','QCOM','TXN','IBM','NOW','INTU','KO','PEP','PG','WMT','MCD',
    'COST','HD','NKE','SBUX','TGT','LOW','DIS','CL','KMB','JNJ','UNH','PFE','MRK',
    'ABBV','TMO','ABT','LLY','BMY','AMGN','GILD','CVS','JPM','BAC','WFC','GS','MS',
    'C','AXP','BLK','SCHW','USB','XOM','CVX','COP','SLB','EOG','PSX','LIN','FCX',
    'NEM','SO','DUK','BA','CAT','GE','HON','UPS','UNP','MMM','LMT','RTX','DE','T',
    'VZ','CMCSA','NFLX','TSLA','COIN','PLTR','SHOP','UBER','ABNB']


def _load_dotenv():
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip())


def _keys():
    _load_dotenv()
    raw = os.environ.get("ALPHAVANTAGE_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip() and k.strip() != "demo"]
    return keys or [os.environ.get("ALPHAVANTAGE_API_KEY", "demo")]


def load_px(sym):
    p = UNI / f"{sym}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    return (df["AdjClose"] if "AdjClose" in df else df["Close"]).astype(float)


def _num(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def fetch_fundamentals(symbols=DEFAULT_UNIVERSE, sleep_s=1.0):
    import urllib.request
    keys = _keys(); kc = itertools.cycle(keys)
    print(f"[fetch] {len(symbols)} symbols x 2 endpoints, {len(keys)} keys")
    for sym in symbols:
        cp = FCACHE / f"{sym}.json"
        if cp.exists():
            continue
        rec, ok = {}, True
        for func in ("INCOME_STATEMENT", "BALANCE_SHEET"):
            url = (f"https://www.alphavantage.co/query?function={func}"
                   f"&symbol={sym}&apikey={next(kc)}")
            try:
                with urllib.request.urlopen(url, timeout=30) as r:
                    js = json.load(r)
            except Exception as e:
                print(f"  {sym}: {type(e).__name__}"); ok = False; break
            if "quarterlyReports" not in js:
                print(f"  {sym}: {func} limited -> {str(list(js.values())[:1])[:50]}")
                ok = False; break
            rec[func] = js["quarterlyReports"]
            time.sleep(sleep_s)
        if ok:
            json.dump(rec, open(cp, "w"))
            print(f"  {sym}: cached {len(rec['INCOME_STATEMENT'])} quarters")
        time.sleep(sleep_s)


def parse_factors(rec):
    inc = {r["fiscalDateEnding"]: r for r in rec.get("INCOME_STATEMENT", [])}
    bal = {r["fiscalDateEnding"]: r for r in rec.get("BALANCE_SHEET", [])}
    rows = []
    for d in sorted(set(inc) & set(bal)):
        i, b = inc[d], bal[d]
        gp, ni = _num(i.get("grossProfit")), _num(i.get("netIncome"))
        ta, eq = _num(b.get("totalAssets")), _num(b.get("totalShareholderEquity"))
        rows.append((pd.Timestamp(d), gp / ta if ta else np.nan,
                     ni / eq if eq else np.nan))
    return pd.DataFrame(rows, columns=["date", "gross_prof", "roe"])


def build_panel(symbols=DEFAULT_UNIVERSE, fwd_days=21):
    rows = []
    for sym in symbols:
        cp = FCACHE / f"{sym}.json"
        px = load_px(sym)
        if not cp.exists() or px is None:
            continue
        for _, f in parse_factors(json.load(open(cp))).iterrows():
            avail = f["date"] + pd.Timedelta(days=FILING_LAG_DAYS)
            fut = px.loc[px.index >= avail]
            if len(fut) <= fwd_days:
                continue
            rows.append(dict(date=pd.Timestamp(avail.year, avail.month, 1), ticker=sym,
                             gross_prof=f["gross_prof"], roe=f["roe"],
                             fwd_ret=float(fut.iloc[fwd_days] / fut.iloc[0] - 1)))
    return pd.DataFrame(rows)


def run_ic(symbols=DEFAULT_UNIVERSE):
    panel = build_panel(symbols)
    if panel.empty:
        print("No cached fundamentals. Run `python fundamentals_book.py fetch`.")
        return
    print(f"SHOT 5 -- FUNDAMENTALS rank-IC ({panel.ticker.nunique()} names, {len(panel)} obs)")
    for col in ("gross_prof", "roe"):
        print(f"\n  factor = {col}")
        gate.ic_gate(panel, col, fwd="fwd_ret")


def _selftest():
    rec = {"INCOME_STATEMENT": [{"fiscalDateEnding": "2023-12-31",
                                 "grossProfit": "100", "netIncome": "40"}],
           "BALANCE_SHEET": [{"fiscalDateEnding": "2023-12-31",
                              "totalAssets": "500", "totalShareholderEquity": "200"}]}
    f = parse_factors(rec)
    assert abs(f.iloc[0]["gross_prof"] - 0.2) < 1e-9 and abs(f.iloc[0]["roe"] - 0.2) < 1e-9
    print("parser OK (gross_prof=0.2, roe=0.2)")
    rng = np.random.default_rng(0); rows = []
    for m in pd.date_range("2015-01-01", periods=40, freq="3ME"):
        for k in range(25):
            q = rng.normal()
            rows.append(dict(date=pd.Timestamp(m.year, m.month, 1), ticker=k,
                             gross_prof=q, fwd_ret=0.03 * q + rng.normal(scale=0.06)))
    assert gate.ic_gate(pd.DataFrame(rows), "gross_prof")["passed"]
    print("OK: fundamentals pipeline validated. Fetch on user machine for the real IC.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    {"fetch": fetch_fundamentals, "ic": run_ic}.get(cmd, _selftest)()
