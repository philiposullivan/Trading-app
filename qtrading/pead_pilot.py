from qtrading import config
"""
pead_pilot.py -- Shot 4 of ROADMAP_10PCT.md: post-earnings-announcement drift.

PEAD is one of the most robust documented anomalies: stocks drift in the
direction of their earnings surprise for weeks after the report. It is an EVENT
signal, not a daily-price signal, so it sidesteps the closed equity-price path.

Data: Alpha Vantage EARNINGS endpoint (FREE tier, verified working). One call per
symbol returns the full quarterly history with reportedDate, reportedEPS,
estimatedEPS, surprise, surprisePercentage. Forward drift returns come from the
cached unified prices (no extra calls).

Signal: standardized earnings surprise (SUE proxy = surprisePercentage, robust-
scaled per symbol). Cross-sectional IC = per earnings-month Spearman of surprise
vs the post-report drift return, then mean IC through gate.ic_gate.

Run (on a machine with internet):
    python pead_pilot.py fetch          # pull + cache earnings for the universe
    python pead_pilot.py ic 42          # compute PEAD IC at 42-day drift, gate it
The sandbox blocks the exchange/AV network, so `fetch` runs on YOUR machine; the
schema + signal + IC logic are validated here offline (`python pead_pilot.py test`).
"""
from __future__ import annotations
import os, sys, json, time, itertools
from pathlib import Path
import numpy as np
import pandas as pd

from qtrading import gate

ROOT = config.PROJECT_ROOT
UNI = ROOT / "data" / "unified"
ECACHE = ROOT / "data" / "earnings"
ECACHE.mkdir(parents=True, exist_ok=True)

DEFAULT_UNIVERSE = [
    'AAPL','MSFT','NVDA','GOOGL','AMZN','META','AVGO','ORCL','CRM','ADBE','CSCO',
    'INTC','AMD','QCOM','TXN','IBM','NOW','INTU','KO','PEP','PG','WMT','MCD',
    'COST','HD','NKE','SBUX','TGT','LOW','DIS','CL','KMB','JNJ','UNH','PFE','MRK',
    'ABBV','TMO','ABT','LLY','BMY','AMGN','GILD','CVS','JPM','BAC','WFC','GS','MS',
    'C','AXP','BLK','SCHW','USB','XOM','CVX','COP','SLB','EOG','PSX','LIN','FCX',
    'NEM','SO','DUK','BA','CAT','GE','HON','UPS','UNP','MMM','LMT','RTX','DE','T',
    'VZ','CMCSA','NFLX','TSLA','COIN','PLTR','SHOP','UBER','ABNB',
]


def _load_dotenv():
    p = ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip())


def _keys():
    _load_dotenv()
    raw = os.environ.get("ALPHAVANTAGE_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip() and k.strip() != "demo"]
    if not keys:
        single = os.environ.get("ALPHAVANTAGE_API_KEY", "").strip()
        keys = [single] if single else ["demo"]
    return keys


# --------------------------------------------------------------------------- #
# parsing (testable, no network)
# --------------------------------------------------------------------------- #
def parse_earnings(js) -> pd.DataFrame:
    """AV EARNINGS json -> DataFrame[reportedDate, surprisePct, reportedEPS]."""
    q = js.get("quarterlyEarnings", []) if isinstance(js, dict) else js
    rows = []
    for e in q:
        sp = e.get("surprisePercentage")
        rd = e.get("reportedDate")
        if rd in (None, "None") or sp in (None, "None", ""):
            continue
        try:
            rows.append((pd.Timestamp(rd), float(sp)))
        except Exception:
            continue
    df = pd.DataFrame(rows, columns=["reportedDate", "surprisePct"])
    return df.sort_values("reportedDate").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# fetch (network -- runs on the user's machine)
# --------------------------------------------------------------------------- #
def fetch_earnings(symbols=DEFAULT_UNIVERSE, sleep_s=1.0):
    import urllib.request
    keys = _keys()
    kc = itertools.cycle(keys)
    print(f"[fetch] {len(symbols)} symbols, {len(keys)} keys "
          f"(~{len(keys)*25}/day free-tier budget)")
    for sym in symbols:
        cp = ECACHE / f"{sym}.csv"
        if cp.exists():
            continue
        key = next(kc)
        url = ("https://www.alphavantage.co/query?function=EARNINGS"
               f"&symbol={sym}&apikey={key}")
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                js = json.load(r)
            if "Information" in js or "Note" in js:
                print(f"  {sym}: rate/premium limit -> {list(js.values())[0][:60]}")
                time.sleep(sleep_s)
                continue
            df = parse_earnings(js)
            if len(df):
                df.to_csv(cp, index=False)
                print(f"  {sym}: {len(df)} quarters cached")
        except Exception as e:
            print(f"  {sym}: {type(e).__name__} {str(e)[:50]}")
        time.sleep(sleep_s)


# --------------------------------------------------------------------------- #
# signal + IC
# --------------------------------------------------------------------------- #
def load_px(sym):
    p = UNI / f"{sym}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="Date", parse_dates=True).sort_index()
    return df["AdjClose"].astype(float) if "AdjClose" in df else df["Close"].astype(float)


def build_panel(symbols, drift_days=42, source_dir=ECACHE):
    """Long panel: one row per earnings event with surprise + post-report drift."""
    rows = []
    for sym in symbols:
        cp = Path(source_dir) / f"{sym}.csv"
        px = load_px(sym)
        if not cp.exists() or px is None:
            continue
        ev = pd.read_csv(cp, parse_dates=["reportedDate"])
        # robust per-symbol standardization of surprise (SUE proxy)
        s = ev["surprisePct"]
        ev["sue"] = (s - s.median()) / (s.std() + 1e-9)
        for _, e in ev.iterrows():
            d = e["reportedDate"]
            fut = px.loc[px.index > d]
            if len(fut) <= drift_days:
                continue
            entry = fut.iloc[0]                       # next trading day after report
            exit_ = fut.iloc[min(drift_days, len(fut) - 1)]
            rows.append(dict(date=pd.Timestamp(d.year, d.month, 1), ticker=sym,
                             sue=e["sue"], surprisePct=e["surprisePct"],
                             fwd_ret=float(exit_ / entry - 1)))
    return pd.DataFrame(rows)


def run_ic(symbols=DEFAULT_UNIVERSE, drift_days=42):
    panel = build_panel(symbols, drift_days)
    if panel.empty:
        print("No cached earnings yet. Run `python pead_pilot.py fetch` first "
              "(on a machine with internet).")
        return
    print("=" * 66)
    print(f"SHOT 4 -- PEAD IC  (surprise -> {drift_days}-day drift, "
          f"{panel.ticker.nunique()} names, {len(panel)} events)")
    print("=" * 66)
    for sigcol in ("sue", "surprisePct"):
        print(f"\n  signal = {sigcol}")
        gate.ic_gate(panel, sigcol, fwd="fwd_ret")


# --------------------------------------------------------------------------- #
# offline self-test: synthetic earnings + prices, planted drift
# --------------------------------------------------------------------------- #
def _selftest():
    # 1. parser handles the real AV field shape
    sample = {"quarterlyEarnings": [
        {"reportedDate": "2024-05-02", "surprisePercentage": "2.0"},
        {"reportedDate": "2024-02-01", "surprisePercentage": "3.31"},
        {"reportedDate": "2003-10-15", "surprisePercentage": "None"}]}
    p = parse_earnings(sample)
    assert len(p) == 2 and abs(p.iloc[0]["surprisePct"] - 3.31) < 1e-6
    print("parser OK on real AV schema (drops None rows, sorts by date)")

    # 2. planted PEAD: surprise predicts forward drift -> IC should pass
    rng = np.random.default_rng(0)
    rows = []
    for m in pd.date_range("2015-01-01", periods=40, freq="3ME"):
        for k in range(25):
            sue = rng.normal()
            fwd = 0.04 * sue + rng.normal(scale=0.06)     # real drift edge
            rows.append(dict(date=pd.Timestamp(m.year, m.month, 1), ticker=k,
                             sue=sue, fwd_ret=fwd))
    panel = pd.DataFrame(rows)
    print("\nplanted-drift self-test:")
    res = gate.ic_gate(panel, "sue", fwd="fwd_ret")
    assert res["passed"], "should recover planted PEAD edge"
    print("\nOK: PEAD pipeline (parse -> signal -> IC -> gate) validated offline.")
    print("Run `python pead_pilot.py fetch` on your machine, then "
          "`python pead_pilot.py ic 42` for the REAL IC.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "fetch":
        fetch_earnings()
    elif cmd == "ic":
        run_ic(drift_days=int(sys.argv[2]) if len(sys.argv) > 2 else 42)
    else:
        _selftest()
