from qtrading import config
"""
fundamentals_pilot.py -- STEP 34 (shot 5): quality/value cross-section.

Free Alpha Vantage endpoints INCOME_STATEMENT + BALANCE_SHEET give quarterly
history. We build the most robust fundamental factor (Novy-Marx gross
profitability = gross profit / total assets) plus ROE, PIT-lagged by a filing
delay so nothing is known before it was public, then rank-IC vs forward return.

Like pead_pilot: fetch on the user's machine (6-key pool, ~25/day each, 2 calls
per symbol so ~12 symbols/day, resumable cache). Logic validated offline here.

Run:  python fundamentals_pilot.py fetch        # cache statements
      python fundamentals_pilot.py ic           # gate the factor IC
      python fundamentals_pilot.py test          # offline self-test
"""
from __future__ import annotations
import os, sys, json, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate
from qtrading.pead_pilot import _keys, DEFAULT_UNIVERSE, load_px  # reuse the key pool + prices

ROOT = config.PROJECT_ROOT
FCACHE = ROOT / "data" / "fundamentals"
FCACHE.mkdir(parents=True, exist_ok=True)
FILING_LAG_DAYS = 75      # ~10-Q filing delay; lag so data is PIT-correct


def _fetch_json(func, sym, key):
    import urllib.request
    url = f"https://www.alphavantage.co/query?function={func}&symbol={sym}&apikey={key}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def fetch_fundamentals(symbols=DEFAULT_UNIVERSE, sleep_s=1.0):
    keys = _keys(); kc = itertools.cycle(keys)
    print(f"[fetch] {len(symbols)} symbols x 2 endpoints, {len(keys)} keys")
    for sym in symbols:
        cp = FCACHE / f"{sym}.json"
        if cp.exists():
            continue
        rec = {}
        ok = True
        for func in ("INCOME_STATEMENT", "BALANCE_SHEET"):
            js = _fetch_json(func, sym, next(kc))
            if "quarterlyReports" not in js:
                print(f"  {sym}: {func} -> {str(list(js.values())[:1])[:60]}")
                ok = False; break
            rec[func] = js["quarterlyReports"]
            time.sleep(sleep_s)
        if ok:
            json.dump(rec, open(cp, "w"))
            print(f"  {sym}: cached {len(rec['INCOME_STATEMENT'])} quarters")
        time.sleep(sleep_s)


def _num(x):
    try:
        return float(x)
    except Exception:
        return np.nan


def parse_factors(rec) -> pd.DataFrame:
    """Return DataFrame indexed by fiscalDateEnding with gross_prof, roe."""
    inc = {r["fiscalDateEnding"]: r for r in rec.get("INCOME_STATEMENT", [])}
    bal = {r["fiscalDateEnding"]: r for r in rec.get("BALANCE_SHEET", [])}
    rows = []
    for d in sorted(set(inc) & set(bal)):
        i, b = inc[d], bal[d]
        gp = _num(i.get("grossProfit"))
        ni = _num(i.get("netIncome"))
        ta = _num(b.get("totalAssets"))
        eq = _num(b.get("totalShareholderEquity"))
        rows.append((pd.Timestamp(d),
                     gp / ta if ta else np.nan,
                     ni / eq if eq else np.nan))
    return pd.DataFrame(rows, columns=["date", "gross_prof", "roe"]).dropna(how="all")


def build_panel(symbols=DEFAULT_UNIVERSE, fwd_days=21):
    rows = []
    for sym in symbols:
        cp = FCACHE / f"{sym}.json"
        px = load_px(sym)
        if not cp.exists() or px is None:
            continue
        fac = parse_factors(json.load(open(cp)))
        for _, f in fac.iterrows():
            avail = f["date"] + pd.Timedelta(days=FILING_LAG_DAYS)   # PIT
            fut = px.loc[px.index >= avail]
            if len(fut) <= fwd_days:
                continue
            entry, exit_ = fut.iloc[0], fut.iloc[fwd_days]
            rows.append(dict(date=pd.Timestamp(avail.year, avail.month, 1),
                             ticker=sym, gross_prof=f["gross_prof"], roe=f["roe"],
                             fwd_ret=float(exit_ / entry - 1)))
    return pd.DataFrame(rows)


def run_ic(symbols=DEFAULT_UNIVERSE):
    panel = build_panel(symbols)
    if panel.empty:
        print("No cached fundamentals. Run `python fundamentals_pilot.py fetch` "
              "(user machine).")
        return
    print("=" * 64)
    print(f"SHOT 5 -- FUNDAMENTALS rank-IC ({panel.ticker.nunique()} names, "
          f"{len(panel)} obs)")
    print("=" * 64)
    for col in ("gross_prof", "roe"):
        print(f"\n  factor = {col}")
        gate.ic_gate(panel, col, fwd="fwd_ret")


def _selftest():
    # parser on a minimal real-shape record
    rec = {"INCOME_STATEMENT": [{"fiscalDateEnding": "2023-12-31",
                                 "grossProfit": "100", "netIncome": "40"}],
           "BALANCE_SHEET": [{"fiscalDateEnding": "2023-12-31",
                              "totalAssets": "500", "totalShareholderEquity": "200"}]}
    f = parse_factors(rec)
    assert abs(f.iloc[0]["gross_prof"] - 0.2) < 1e-9 and abs(f.iloc[0]["roe"] - 0.2) < 1e-9
    print("parser OK (gross_prof=0.2, roe=0.2)")
    # planted-IC gate check
    rng = np.random.default_rng(0); rows = []
    for m in pd.date_range("2015-01-01", periods=40, freq="3ME"):
        for k in range(25):
            q = rng.normal()
            rows.append(dict(date=pd.Timestamp(m.year, m.month, 1), ticker=k,
                             gross_prof=q, fwd_ret=0.03 * q + rng.normal(scale=0.06)))
    assert gate.ic_gate(pd.DataFrame(rows), "gross_prof")["passed"]
    print("OK: fundamentals pipeline (parse -> factor -> IC -> gate) validated.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "fetch":
        fetch_fundamentals()
    elif cmd == "ic":
        run_ic()
    else:
        _selftest()
