"""
insider_scrape.py -- robust OpenInsider scraper. Detects the data table by
CONTENT (ticker-like / date-like columns), not header names, and falls back to
Selenium if the rows are JS-rendered (not in static HTML). Saves
data/insider/purchases.csv. Runs on the user machine.
"""
from __future__ import annotations
import re, sys
from io import StringIO
from pathlib import Path
import pandas as pd

ICACHE = Path("data/insider"); ICACHE.mkdir(parents=True, exist_ok=True)
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
TICKER_RE = re.compile(r"^[A-Z][A-Z.\-]{0,5}$")


def url(cnt=5000, daysago=720):
    return ("http://openinsider.com/screener?s=&o=&pl=&ph=&ll=&lh=&fd=-1&fdr="
            f"&td=0&tdr=&fdlyl=&fdlyh=&daysago={daysago}&xp=1&xs=&vl=&vh=&ocl="
            f"&och=&sic1=-1&sicl=100&sich=9999&grp=0&sortcol=0&cnt={cnt}&page=1")


def fetch_static(u):
    import urllib.request
    req = urllib.request.Request(u, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")


def fetch_selenium(u):
    """JS-rendered fallback. Needs `pip install selenium` + Chrome (Selenium
    Manager auto-fetches chromedriver)."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    import time
    o = Options()
    o.add_argument("--headless=new"); o.add_argument("--disable-gpu")
    o.add_argument(f"user-agent={UA}")
    d = webdriver.Chrome(options=o)
    try:
        d.get(u); time.sleep(4)
        return d.page_source
    finally:
        d.quit()


def parse_data_table(html):
    """Find the insider table by content: a column of tickers + a column of
    dates. Returns DataFrame[filing_date, trade_date, ticker, title, value]."""
    tables = pd.read_html(StringIO(html))
    print(f"  parsed {len(tables)} tables; shapes={[t.shape for t in tables]}")
    best = None
    for t in tables:
        if t.shape[0] < 3 or t.shape[1] < 6:
            continue
        # which column is mostly tickers?
        tick_col = None
        for c in t.columns:
            vals = t[c].astype(str).str.strip()
            if (vals.apply(lambda x: bool(TICKER_RE.match(x))).mean()) > 0.7:
                tick_col = c; break
        if tick_col is None:
            continue
        # date columns
        date_cols = []
        for c in t.columns:
            d = pd.to_datetime(t[c], errors="coerce")
            if d.notna().mean() > 0.7:
                date_cols.append(c)
        if not date_cols:
            continue
        best = (t, tick_col, date_cols)
        break
    if best is None:
        return None
    t, tick_col, date_cols = best
    out = pd.DataFrame({"ticker": t[tick_col].astype(str).str.strip()})
    out["filing_date"] = pd.to_datetime(t[date_cols[0]], errors="coerce")
    out["trade_date"] = pd.to_datetime(t[date_cols[min(1, len(date_cols) - 1)]],
                                       errors="coerce")
    # value column = the one with $ or large numbers (best-effort)
    out["title"] = ""
    out["value"] = ""
    out = out.dropna(subset=["trade_date"])
    out = out[out["ticker"].apply(lambda x: bool(TICKER_RE.match(x)))]
    return out


def main():
    u = url()
    html = fetch_static(u)
    df = parse_data_table(html)
    if df is None or len(df) < 5:
        print("  static parse found no data rows -> trying Selenium (JS render)")
        try:
            html = fetch_selenium(u)
            df = parse_data_table(html)
        except Exception as e:
            print(f"  Selenium failed: {type(e).__name__} {str(e)[:80]}")
            (ICACHE / "_raw_snippet.txt").write_text(html[:4000], encoding="utf-8")
            return
    if df is None or len(df) < 5:
        (ICACHE / "_raw_snippet.txt").write_text(html[:4000], encoding="utf-8")
        print("  still no data table; saved snippet.")
        return
    df.to_csv(ICACHE / "purchases.csv", index=False)
    print(f"  SAVED {len(df)} purchases ({df.ticker.nunique()} tickers, "
          f"{df.trade_date.min().date()}..{df.trade_date.max().date()})")


if __name__ == "__main__":
    main()
