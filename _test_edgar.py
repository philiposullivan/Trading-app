"""Smoke test edgartools: load one company's financials."""
import warnings
warnings.filterwarnings('ignore')

from edgar import set_identity, Company

set_identity("research.analyst@firm.com")

c = Company("AAPL")
print(f"Company: {c.name}")

# Try getting annual financials
fins = c.get_financials()
print(f"\nFinancials type: {type(fins).__name__}")
print(f"Attrs: {[a for a in dir(fins) if not a.startswith('_')][:20]}")

# Try income statement
try:
    inc = fins.income_statement
    print(f"\nIncome statement type: {type(inc).__name__}")
    print(f"Income statement: {inc}")
except Exception as e:
    print(f"  ! income_statement error: {e}")

# Try balance sheet
try:
    bs = fins.balance_sheet
    print(f"\nBalance sheet type: {type(bs).__name__}")
    print(f"Balance sheet: {bs}")
except Exception as e:
    print(f"  ! balance_sheet error: {e}")
