"""Fetch EDGAR Form-4 purchases for a broad FNSPID-slice universe (so tickers
match the LOCAL FNSPID prices used by insider_gate.py). Runs on the user machine.
Scoped to ~250 names x <=30 Form-4s to keep the batch ~15 min."""
from qtrading import edgar_insider as e
from qtrading import fnspid

uni = fnspid.available_tickers()
# spread across the alphabet (mix of cap sizes), ~250 names
step = max(1, len(uni) // 250)
uni = uni[::step][:250]
print(f"EDGAR Form-4 pull over {len(uni)} FNSPID names (insider open-market buys)")
e.fetch_purchases(uni, max_filings=30, sleep_s=0.15)
print("DONE -> data/insider/edgar_purchases.csv (gate it in-sandbox with insider_gate.py)")
