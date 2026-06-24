"""Inspect the structure of an individual filing to understand get_financial_metrics."""
import warnings
warnings.filterwarnings('ignore')

from edgar import set_identity, Company

set_identity("research.analyst@firm.com")
c = Company("AAPL")

# Get all 10-Qs, examine one
filings = c.get_filings(form="10-Q")
items = list(filings)
print(f"Got {len(items)} 10-Q filings")

fl = items[0]
print(f"\n--- One filing ---")
print(f"type: {type(fl).__name__}")
print(f"attrs: {[a for a in dir(fl) if not a.startswith('_')]}")
print(f"filing_date: {getattr(fl, 'filing_date', None)}")
print(f"period: {getattr(fl, 'period', None)}")
print(f"accession_no: {getattr(fl, 'accession_no', None)}")

print(f"\n--- Calling obj() ---")
try:
    obj = fl.obj()
    print(f"type: {type(obj).__name__}")
    print(f"attrs: {[a for a in dir(obj) if not a.startswith('_')][:40]}")
    print(f"has get_financial_metrics: {hasattr(obj, 'get_financial_metrics')}")
except Exception as e:
    print(f"obj() error: {e}")
    # Try accessing as 10-Q filing differently
    try:
        tenq = fl.obj()
        print(f"obj as 10-Q: {type(tenq)}")
    except Exception as e2:
        print(f"also failed: {e2}")

# Try the latest filing's financials content
print(f"\n--- Latest 10-Q financials ---")
try:
    latest = filings.latest()
    print(f"latest: {latest}")
    print(f"attrs: {[a for a in dir(latest) if not a.startswith('_')]}")
    obj = latest.obj()
    print(f"latest.obj() type: {type(obj).__name__}")
    if hasattr(obj, "get_financial_metrics"):
        m = obj.get_financial_metrics()
        print(f"  metrics: {m}")
except Exception as e:
    print(f"  ! {e}")
