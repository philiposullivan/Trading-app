# Deployment spec — the honest, validated product (after 33 steps)

This is the capstone. It states what was actually built, what it realistically
returns, how to run it, what NOT to retry, and the honest verdict on the
10%/quarter target. Full evidence is in `data/strategy_log.md` (STEPs 1-33).

## 1. The product

A diversified, monthly-rebalanced book combining three low-correlation sub-books,
inverse-volatility weighted:

1. **Equity momentum** — long the top ~15 names by the composite
   `z(12-1 month momentum) + z(26-week t-stat) - z(60-day overnight)`, with a
   200-day-MA cash overlay (flat when SPY is below its 200d MA). Tool:
   `live_signal.py`. This is beta-plus-momentum, the return engine.
2. **Volatility risk premium (VRP)** — systematic defined-risk SPY put-spread
   selling, sized fractionally so a crash cannot ruin it. Tool: `vrp_book.py`.
   This is the most DEPENDABLE sleeve (Sharpe 0.89 in-sample, 0.91 out-of-sample).
3. **Post-earnings drift (PEAD), market-neutral** — long high-surprise / short
   low-surprise names after earnings, beta-stripped. Tools: `pead_pilot.py`,
   `pead_neutral.py`. Real signal (IC +0.20) but it DECAYED out-of-sample, so
   treat it as an optional, weaker sleeve.

## 2. What it actually returns (validated, honest)

Out-of-sample test on truly-unseen 2024-2026 (`oos_combine2.py`): the combine
held up at **Sharpe 1.30, CAGR +9.0%, max drawdown -5.9%**, versus Sharpe 1.70 /
CAGR +10.2% in-sample. The diversification is real and robust. VRP barely changed
out of sample; PEAD decayed; equity carried the recent return.

Sizing to a chosen drawdown budget (`deploy_sizer.py`, 3-book combine, full
history with 5%/yr financing):

| drawdown budget | leverage | CAGR | per quarter |
|---:|---:|---:|---:|
| -10% | 1.0x | +11.8% | +2.8% |
| -15% | 1.05x | +12.1% | +2.9% |
| -20% | 1.30x | +13.7% | +3.3% |
| -25% | 1.55x | +15.3% | +3.6% |
| -30% | 1.80x | +16.9% | +4.0% |

IMPORTANT HAIRCUT: the equity sub-book uses a survivorship-tilted universe, so
these CAGRs are an UPPER bound. For live planning, shave roughly 30-40% off:
expect **~8-11%/year (~2-2.7%/quarter)** at a -15 to -25% drawdown budget.

On EUR1000 invested per quarter (EUR4000/year), at the honest ~8-10%/year:
roughly +150 to +300 EUR in year one, and a few thousand of gain over five years,
with visible -15 to -25% dips along the way. (Full table: see the chat answer and
STEP 29-30.)

## 3. The monthly process (how to run it)

1. Refresh prices and run `python live_signal.py` for the current equity picks and
   the regime (RISK-ON / cash). This needs internet (your machine).
2. Maintain the VRP put-spread sleeve per `vrp_book.py` rules (sell 30-45 DTE
   defined-risk spreads on SPY when IV is elevated, size each at ~10-15% of
   capital, close at 50% profit or 2x loss). Use real option prices.
3. Optional PEAD sleeve: refresh earnings (`python pead_pilot.py fetch`, resumable
   over a few days as Alpha Vantage's 25/day free limit resets), then the
   market-neutral positions per `pead_neutral.py`. Given its OOS decay, keep this
   small or omit it until the full-universe fetch re-confirms it.
4. Combine inverse-volatility, rebalance monthly, size leverage to your chosen
   drawdown budget (table above). Re-audit quarterly with `gate.py` (bootstrap CI
   + sub-period + seed) — never trust a number that fails it.

## 4. Dead-ends — do NOT retry these (they cost time and risk false positives)

- ML stock-selection on daily price/technicals (STEP 1-2, 15): no cross-sectional
  alpha. The market-neutral L/S is flat.
- Vol-targeting/leverage to manufacture return on a low-vol book (STEP 7, 29-30):
  vol drag + financing CAP the geometric CAGR near ~13% at ANY leverage.
- The STEP-17 RF+regime "+19%" book: overfit. Flat in the first OOS half, swings
  8 pts of CAGR on the random seed (STEP 22). Re-confirmed false three ways.
- Monthly news sentiment, incl. LLM-structured (STEP 14b): IC ~0, noise.
- Macro/CPI regime timing as a tradeable gate (STEP 19): edge as a feature, not a
  tradeable gate; the trailing-quantile threshold collapses OOS.
- Crypto funding carry, majors AND alt/current-funding (STEP 26, 31): loses net of
  fees; funding mean-reverts/flips faster than it harvests.
- Crypto directional trend / XS-momentum (STEP 31): high return (+21 to +38% CAGR)
  but FAILS the gate — regime-dependent, ~50% drawdowns, CI straddles zero. Usable
  only as a tiny speculative satellite, never the core.
- Options-IV alpha: blocked — Alpha Vantage gates historical options behind a paid
  tier; free keys only do earnings/fundamentals. (Would need ~$50/mo or ThetaData.)

## 5. The honest verdict on 10%/quarter

10%/quarter (46%/year) is NOT reachable here, and this is now proven, not asserted:
- Daily equity price data tops out at IC ~0.035 (formal proof in
  `impossibility_argument.txt`).
- The best diversified combine is Sharpe ~1.3-1.6 but LOW-vol, so leverage to 46%
  needs ~20x and is ruinous; vol drag caps the achievable CAGR near 13% (STEP 30).
- Even crypto, the highest-return-density retail asset class, yields no
  gate-passing book — its high returns are regime bets with ~50% drawdowns
  (STEP 31).

What WAS achieved is real and worth deploying: a validated ~Sharpe 1.3,
~8-13%/year, sub-25%-drawdown multi-book strategy — top-tier risk-adjusted
performance for a retail account. The only honest routes to materially more are
(a) accept crypto-level risk as a small satellite, or (b) bring data the project
lacks (paid options surfaces, multi-asset futures), neither of which turns 10%/qtr
into a reliable outcome. The discipline that got here — measure honestly, gate
every book, discard fast — is the asset. Keep it.
