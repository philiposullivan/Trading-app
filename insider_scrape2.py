"""
insider_scrape2.py -- OpenInsider scraper using BeautifulSoup to target the
results table directly (table.tinytable), which pandas.read_html mangled via its
colspan headers. Walks <tr>/<td> cells, then detects ticker + date columns by
CONTENT. Static first, Selenium fallback. Saves data/insider/purchases.csv.
"""
from __future__ import annotations
import re, urllib.request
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
    req = urllib.request.Request(u, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")


def fetch_selenium(u):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    import time
    o = Options(); o.add_argument("--headless=new"); o.add_argument("--disable-gpu")
    o.add_argument(f"user-agent={UA}")
    d = webdriver.Chrome(options=o)
    try:
        d.get(u); time.sleep(5); return d.page_source
    finally:
        d.quit()


def parse(html):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="tinytable")
    if table is None:
        tbls = soup.find_all("table")
        table = max(tbls, key=lambda t: len(t.find_all("tr")), default=None)
    if table is None:
        return None
    body = table.find("tbody") or table
    rows = []
    for tr in body.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(cells) >= 6:
            rows.append(cells)
    if len(rows) < 5:
        return None
    df = pd.DataFrame(rows)
    # detect ticker column + date columns by content
    tick_col = None
    for c in df.columns:
        if df[c].astype(str).str.strip().apply(lambda x: bool(TICKER_RE.match(x))).mean() > 0.7:
            tick_col = c; break
    date_cols = [c for c in df.columns
                 if pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.7]
    if tick_col is None or not date_cols:
        print(f"  tinytable parsed {len(df)} rows x {df.shape[1]} cols but no "
              f"ticker/date column detected; sample row: {list(df.iloc[0])[:8]}")
        return None
    out = pd.DataFrame({"ticker": df[tick_col].astype(str).str.strip()})
    out["filing_date"] = pd.to_datetime(df[date_cols[0]], errors="coerce")
    out["trade_date"] = pd.to_datetime(df[date_cols[min(1, len(date_cols) - 1)]], errors="coerce")
    out["title"] = ""; out["value"] = ""
    out = out.dropna(subset=["trade_date"])
    out = out[out["ticker"].apply(lambda x: bool(TICKER_RE.match(x)))]
    return out


def main():
    u = url()
    df = parse(fetch_static(u))
    if df is None or len(df) < 5:
        print("  static tinytable parse empty -> Selenium")
        try:
            df = parse(fetch_selenium(u))
        except Exception as e:
            print(f"  Selenium failed: {type(e).__name__} {str(e)[:80]}"); return
    if df is None or len(df) < 5:
        print("  no data rows found."); return
    df.to_csv(ICACHE / "purchases.csv", index=False)
    print(f"  SAVED {len(df)} purchases, {df.ticker.nunique()} tickers, "
          f"{df.trade_date.min().date()}..{df.trade_date.max().date()}")


if __name__ == "__main__":
    main()
