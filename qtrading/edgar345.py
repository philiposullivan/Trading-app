from qtrading import config
"""
edgar345.py -- STEP 42: bulk insider purchases from SEC's Form 345 quarterly data
sets (the CORRECT method; the per-filing fetch in STEP 41 stalled on SEC
throttling). One ~10MB ZIP per quarter contains EVERY insider transaction as TSVs.
We download each quarter, filter code-'P' open-market PURCHASES, join to the
issuer ticker, and save data/insider/edgar_purchases.csv -> gate in-sandbox with
insider_gate.py on local FNSPID prices.

Default scope 2018-2023 (24 quarters, ~250MB, a few minutes) -- a robust 6-year
sample fully covered by local FNSPID prices. Runs on the user machine.
Run:  python edgar345.py            # download + parse + save
      python edgar345.py test        # offline parser self-test (synthetic TSVs)
"""
from __future__ import annotations
import sys, io, zipfile, urllib.request, time
from pathlib import Path
import pandas as pd

ICACHE = config.PROJECT_ROOT / "data" / "insider"
ICACHE.mkdir(parents=True, exist_ok=True)
BASE = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets"
HEADERS = {"User-Agent": "trading-research philip 120377421@umail.ucc.ie"}
YEARS = range(2006, 2024)          # 2006Q1 .. 2023Q4 (full FNSPID price coverage)


def _get(url):
    req = urllib.request.Request(url, headers=HEADERS)
    return urllib.request.urlopen(req, timeout=120).read()


def _read_tsv(z, name, cols):
    """Read a TSV from the zip, keeping only `cols` (case-insensitive match)."""
    raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw), sep="\t", dtype=str, low_memory=False)
    df.columns = [c.strip().upper() for c in df.columns]
    keep = [c for c in df.columns if c in cols]
    return df[keep]


def parse_zip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    names = {n.upper(): n for n in z.namelist()}
    sub = _read_tsv(z, names["SUBMISSION.TSV"],
                    {"ACCESSION_NUMBER", "ISSUERTRADINGSYMBOL"})
    nt = _read_tsv(z, names["NONDERIV_TRANS.TSV"],
                   {"ACCESSION_NUMBER", "TRANS_DATE", "TRANS_CODE"})
    nt = nt[nt["TRANS_CODE"] == "P"]                       # open-market purchase
    m = nt.merge(sub, on="ACCESSION_NUMBER", how="left")
    m["date"] = pd.to_datetime(m["TRANS_DATE"], errors="coerce")
    m["ticker"] = m["ISSUERTRADINGSYMBOL"].astype(str).str.upper().str.strip()
    m["who"] = m["ACCESSION_NUMBER"]                       # distinct filer ~ insider
    m = m.dropna(subset=["date"])
    m = m[m["ticker"].str.match(r"^[A-Z][A-Z.\-]{0,5}$", na=False)]
    return m[["date", "ticker", "who"]]


def run(years=YEARS):
    parts = []
    for y in years:
        for q in (1, 2, 3, 4):
            url = f"{BASE}/{y}q{q}_form345.zip"
            try:
                df = parse_zip(_get(url))
                parts.append(df)
                print(f"  {y}q{q}: {len(df)} code-P purchases", flush=True)
            except Exception as e:
                print(f"  {y}q{q}: {type(e).__name__} {str(e)[:50]}", flush=True)
            time.sleep(2.0)        # avoid SEC bulk-download throttling (>24 rapid)
    if not parts:
        print("no data downloaded."); return
    out = pd.concat(parts, ignore_index=True).drop_duplicates()
    out.to_csv(ICACHE / "edgar_purchases.csv", index=False)
    print(f"SAVED {len(out)} purchases, {out.ticker.nunique()} tickers, "
          f"{out.date.min().date()}..{out.date.max().date()}")
    print("Now gate in-sandbox: python insider_gate.py")


def _selftest():
    # build a synthetic Form-345 zip and confirm parse keeps P and the ticker join
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv",
                   "ACCESSION_NUMBER\tISSUERTRADINGSYMBOL\nACC1\tABC\nACC2\tXYZ\n")
        z.writestr("NONDERIV_TRANS.tsv",
                   "ACCESSION_NUMBER\tTRANS_DATE\tTRANS_CODE\n"
                   "ACC1\t10-MAY-2022\tP\nACC1\t10-MAY-2022\tS\nACC2\t11-MAY-2022\tP\n")
    df = parse_zip(buf.getvalue())
    assert len(df) == 2 and set(df.ticker) == {"ABC", "XYZ"}, df
    print("Form-345 parser OK: kept 2 P-buys (ABC, XYZ), dropped the S sale.")
    print("Run `python edgar345.py` on the user machine (downloads 24 quarterly ZIPs).")


if __name__ == "__main__":
    (_selftest if (len(sys.argv) > 1 and sys.argv[1] == "test") else run)()
