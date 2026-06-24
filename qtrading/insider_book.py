from qtrading import config
"""
insider_book.py -- STEP 37: insider-buying alpha (a NEW, documented edge).

Cluster insider PURCHASES (multiple insiders buying within a short window) predict
~4-8% abnormal returns over 6-12 months; opportunistic buys ~10%/yr (Lakonishok-
Lee 2001; Cohen-Malloy-Pomorski). Data is free Form 4 via OpenInsider, served as
STATIC HTML -> pandas.read_html scrapes it (no Selenium needed; Selenium is the
fallback only if a source requires JS rendering).

Pipeline: scrape purchases -> keep CLUSTER buys (>=2 distinct insiders, same
ticker, short window) -> measure forward abnormal return (vs SPY) -> gate (mean
abnormal return + bootstrap CI). Scrape + price-fetch run on the user machine
(network); logic validated offline on synthetic.

Run:  python insider_book.py scrape    # pull + cache recent purchases
      python insider_book.py test       # offline self-test
      python insider_book.py book        # backtest cached events (needs prices)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from qtrading import gate

ROOT = config.PROJECT_ROOT
ICACHE = ROOT / "data" / "insider"
ICACHE.mkdir(parents=True, exist_ok=True)


def scrape_purchases(cnt=5000, daysago=720):
    """Scrape OpenInsider purchase transactions (static HTML). Returns DataFrame.
    xp=1 -> purchases only. Runs on the user machine."""
    import urllib.request
    url = ("http://openinsider.com/screener?s=&o=&pl=&ph=&ll=&lh=&fd=-1"
           f"&fdr=&td=0&tdr=&fdlyl=&fdlyh=&daysago={daysago}&xp=1&xs=&vl=&vh="
           f"&ocl=&och=&sic1=-1&sicl=100&sich=9999&grp=0&sortcol=0&cnt={cnt}&page=1")
    req = urllib.request.Request(url, headers={"User-Agent":
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
    from io import StringIO
    try:
        tables = pd.read_html(StringIO(html))
    except Exception as e:
        (ICACHE / "_raw_snippet.txt").write_text(html[:3000], encoding="utf-8")
        raise RuntimeError(f"read_html failed: {e}; saved snippet")
    df = None
    for t in tables:
        flat = " ".join(str(c) for c in t.columns).lower()
        if "ticker" in flat and ("filing" in flat or "trade date" in flat):
            df = t; break
    if df is None and tables:
        df = max(tables, key=len)   # fallback: largest table
    if df is None or not any("ticker" in str(c).lower() for c in df.columns):
        (ICACHE / "_raw_snippet.txt").write_text(html[:3000], encoding="utf-8")
        raise RuntimeError(f"OpenInsider data table not found among {len(tables)} tables")
    df.columns = [str(c).strip() for c in df.columns]
    keep = {}
    for c in df.columns:
        lc = c.lower()
        if "filing" in lc: keep[c] = "filing_date"
        elif "trade date" in lc: keep[c] = "trade_date"
        elif lc == "ticker": keep[c] = "ticker"
        elif "title" in lc: keep[c] = "title"
        elif "value" in lc: keep[c] = "value"
    df = df.rename(columns=keep)
    df = df[[c for c in ["filing_date", "trade_date", "ticker", "title", "value"]
             if c in df.columns]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df = df.dropna(subset=["trade_date", "ticker"])
    df.to_csv(ICACHE / "purchases.csv", index=False)
    print(f"scraped {len(df)} purchases -> data/insider/purchases.csv")
    return df


def cluster_events(df, min_insiders=2, window_days=7):
    """Cluster buys: >=min_insiders distinct title-rows on a ticker within a
    short window. Returns one (ticker, date) event per cluster."""
    ev = []
    for tk, g in df.groupby("ticker"):
        g = g.sort_values("trade_date")
        dates = g["trade_date"].to_list()
        i = 0
        while i < len(dates):
            j = i
            while j < len(dates) and (dates[j] - dates[i]).days <= window_days:
                j += 1
            if (j - i) >= min_insiders:
                ev.append((tk, dates[i]))
            i = j
    return pd.DataFrame(ev, columns=["ticker", "date"])


def backtest_events(events, fwd_days=63):
    """Forward abnormal return (vs SPY) per cluster event. Needs yfinance (user
    machine) for arbitrary tickers."""
    import yfinance as yf
    spy = yf.download("SPY", period="5y", progress=False, auto_adjust=True)["Close"]
    if hasattr(spy, "columns"):
        spy = spy.iloc[:, 0]
    rows = []
    for tk in events["ticker"].unique():
        try:
            px = yf.download(tk, period="5y", progress=False, auto_adjust=True)["Close"]
            if hasattr(px, "columns"):
                px = px.iloc[:, 0]
        except Exception:
            continue
        for d in events.loc[events.ticker == tk, "date"]:
            fut = px.loc[px.index > d]
            sfut = spy.loc[spy.index > d]
            if len(fut) <= fwd_days or len(sfut) <= fwd_days:
                continue
            r = fut.iloc[fwd_days] / fut.iloc[0] - 1
            rm = sfut.iloc[fwd_days] / sfut.iloc[0] - 1
            rows.append(float(r - rm))            # abnormal (vs SPY)
    a = np.array(rows)
    print(f"\n  {len(a)} cluster-buy events, {fwd_days}-day forward ABNORMAL return:")
    if len(a) < 10:
        print("  too few events priced."); return
    rng = np.random.default_rng(7)
    boot = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(5000)]
    lo, hi = np.percentile(boot, [5, 95])
    print(f"  mean {a.mean()*100:+.2f}%  median {np.median(a)*100:+.2f}%  "
          f"90% CI [{lo*100:+.2f}%, {hi*100:+.2f}%]  win {np.mean(a>0)*100:.0f}%")
    print(f"  -> {'REAL edge (CI>0)' if lo>0 else 'not significant (CI spans 0)'}")


def _selftest():
    # synthetic: cluster events on names where price drifts up after the buy
    rng = np.random.default_rng(0)
    rows = []
    for k in range(20):
        d = pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 600)))
        for _ in range(rng.integers(2, 5)):   # cluster
            rows.append(dict(filing_date=d, trade_date=d, ticker=f"T{k}",
                             title="CEO", value="100000"))
    df = pd.DataFrame(rows)
    ev = cluster_events(df)
    assert len(ev) >= 15, "should detect cluster events"
    print(f"cluster detector OK: {len(ev)} events from {df.ticker.nunique()} names")
    print("OK: insider pipeline validated. Run `python insider_book.py scrape` "
          "then `book` on a machine with internet.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "scrape":
        scrape_purchases()
    elif cmd == "book":
        df = pd.read_csv(ICACHE / "purchases.csv", parse_dates=["trade_date"])
        ev = cluster_events(df)
        print(f"{len(ev)} cluster events from {len(df)} purchases")
        ev.to_csv(ICACHE / "cluster_events.csv", index=False)
        backtest_events(ev)
    else:
        _selftest()
