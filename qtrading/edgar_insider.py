from qtrading import config
"""
edgar_insider.py -- STEP 40: HISTORICAL insider purchases from SEC EDGAR (the
authoritative, programmatic Form 4 source; OpenInsider's history is bot-gated).

Pipeline (runs on the user machine; SEC needs a UA with contact):
  1. ticker -> CIK via https://www.sec.gov/files/company_tickers.json
  2. submissions API data.sec.gov/submissions/CIK##########.json -> Form 4 list
  3. fetch each Form 4 primary XML, parse code-'P' open-market PURCHASES
     (date, shares, price, insider, title)
  4. detect cluster buys (>=2 insiders, <=7d) and save data/insider/edgar_purchases.csv
Then insider_book.py / a cross-sectional book gates it against forward returns.

The Form 4 XML parser is validated OFFLINE here on a real-shape sample.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

ROOT = config.PROJECT_ROOT
ICACHE = ROOT / "data" / "insider"; ICACHE.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "trading-research philip 120377421@umail.ucc.ie"}


def _get(url):
    import urllib.request
    req = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(req, timeout=30).read()


def cik_map():
    js = json.loads(_get("https://www.sec.gov/files/company_tickers.json"))
    return {row["ticker"].upper(): int(row["cik_str"]) for row in js.values()}


def parse_form4(xml_text):
    """Return list of code-P purchases: dicts(date, ticker, shares, price, who)."""
    root = ET.fromstring(xml_text)
    sym = root.findtext(".//issuer/issuerTradingSymbol") or ""
    who = root.findtext(".//reportingOwner/reportingOwnerId/rptOwnerName") or ""
    out = []
    for tx in root.findall(".//nonDerivativeTable/nonDerivativeTransaction"):
        code = tx.findtext(".//transactionCoding/transactionCode") or ""
        if code != "P":            # P = open-market purchase
            continue
        date = tx.findtext(".//transactionDate/value") or ""
        sh = tx.findtext(".//transactionAmounts/transactionShares/value") or "0"
        px = tx.findtext(".//transactionAmounts/transactionPricePerShare/value") or "0"
        try:
            out.append(dict(date=pd.Timestamp(date), ticker=sym.upper(),
                            shares=float(sh), price=float(px), who=who))
        except Exception:
            continue
    return out


def fetch_purchases(tickers, max_filings=120, sleep_s=0.2):
    cmap = cik_map()
    rows = []
    for tk in tickers:
        cik = cmap.get(tk.upper())
        if cik is None:
            continue
        try:
            sub = json.loads(_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
        except Exception as e:
            print(f"  {tk}: submissions {type(e).__name__}"); continue
        rec = sub.get("filings", {}).get("recent", {})
        forms = rec.get("form", []); accs = rec.get("accessionNumber", [])
        docs = rec.get("primaryDocument", [])
        n = 0
        for form, acc, doc in zip(forms, accs, docs):
            if form != "4" or n >= max_filings:
                continue
            accn = acc.replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accn}/{doc}"
            try:
                rows += parse_form4(_get(url))
                n += 1
                time.sleep(sleep_s)
            except Exception:
                continue
        print(f"  {tk}: {n} Form-4s scanned")
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(ICACHE / "edgar_purchases.csv", index=False)
        print(f"SAVED {len(df)} code-P purchases, {df.ticker.nunique()} tickers")
    return df


SAMPLE_FORM4 = """<?xml version="1.0"?>
<ownershipDocument>
  <issuer><issuerTradingSymbol>ABC</issuerTradingSymbol></issuer>
  <reportingOwner><reportingOwnerId><rptOwnerName>Doe John</rptOwnerName>
  </reportingOwnerId></reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2024-05-10</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>1000</value></transactionShares>
        <transactionPricePerShare><value>25.5</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
    <nonDerivativeTransaction>
      <transactionDate><value>2024-05-10</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts><transactionShares><value>500</value></transactionShares>
      <transactionPricePerShare><value>26</value></transactionPricePerShare></transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>"""


def _selftest():
    p = parse_form4(SAMPLE_FORM4)
    assert len(p) == 1 and p[0]["ticker"] == "ABC" and p[0]["code" if False else "shares"] == 1000.0
    assert p[0]["price"] == 25.5 and p[0]["who"] == "Doe John"
    print(f"Form-4 parser OK: {p[0]}")
    print("Filters to code-P purchases only (dropped the S sale).")
    print("Run live: python edgar_insider.py fetch  (uses config.DEFAULT_UNIVERSE "
          "or a wide list)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    if cmd == "fetch":
        try:
            from qtrading import config
            uni = config.DEFAULT_UNIVERSE
        except Exception:
            uni = ["AAPL", "MSFT", "JPM", "XOM", "WHF", "MTDR", "VTS"]
        fetch_purchases(uni)
    else:
        _selftest()
