"""Task 0 (NEXT_STEPS.md): EV strategy LOCKED single-train OOS test.

Train <= 2021-12-31, test untouched on 2022-2026 using the unified yfinance-first
price series (covers liquid US equities 1980-..today, including the 2024-2026
window that FNSPID lacks).

Run as: python run_ev_oos.py [horizon]
"""
from __future__ import annotations

import sys

from qtrading import ev_strategy as ev


def main(horizon: int = 10, **kw):
    ev.run_oos(
        horizon=horizon,
        train_end_year=2021,  # train <= 2021
        test_start=2022,      # test 2022..2026 (untouched)
        test_end=2026,
        source="unified",
        adjusted=True,
        **kw,
    )


if __name__ == "__main__":
    h = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    main(horizon=h)
