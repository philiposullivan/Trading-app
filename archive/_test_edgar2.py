"""Test get_financial_metrics and quarterly financials."""
import warnings
warnings.filterwarnings('ignore')

from edgar import set_identity, Company
from edgar.financials import Financials  # for typing

set_identity("research.analyst@firm.com")
c = Company("AAPL")

# Try the metrics shortcut
fins = c.get_financials()
print("=== get_financial_metrics() ===")
try:
    metrics = fins.get_financial_metrics()
    print(f"type: {type(metrics).__name__}")
    print(f"repr: {metrics}")
except Exception as e:
    print(f"  ! {e}")

# Try calling income_statement() to get the actual report
print("\n=== income_statement() ===")
try:
    inc = fins.income_statement()
    print(f"type: {type(inc).__name__}")
    print(f"dir: {[a for a in dir(inc) if not a.startswith('_')][:30]}")
except Exception as e:
    print(f"  ! {e}")

# Try quarterly financials
print("\n=== get_quarterly_financials() ===")
try:
    qf = c.get_quarterly_financials()
    print(f"type: {type(qf).__name__}")
    print(f"repr: {qf}")
except Exception as e:
    print(f"  ! quarterly error: {e}")

# Try filings history (10-Q)
print("\n=== get_filings(form='10-Q') ===")
try:
    filings = c.get_filings(form="10-Q")
    latest = filings.latest()
    print(f"latest 10-Q filing_date: {latest.filing_date}")
    print(f"latest 10-Q period: {latest.period}")
except Exception as e:
    print(f"  ! filings 10-Q error: {e}")
