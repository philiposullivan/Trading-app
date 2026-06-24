"""
options_signals.py -- option-implied cross-sectional signals.

These are the signals the academic literature finds carry information that is NOT
in daily price/volume (the exact gap the impossibility argument named). Each is
computable from one end-of-day option chain snapshot per name, plus a short
trailing history for the rank/realized-vol terms.

Signals and their documented predictive sign (cross-section, ~1 month horizon):
  iv_skew      Xing-Zhang-Zhao (2010): IV(OTM put) - IV(ATM call). A steeper
               smirk predicts LOWER future returns -> predictive sign NEGATIVE.
  vol_spread   Cremers-Weinbaum (2010): OI-weighted IV(call) - IV(put) at matched
               strike/expiry (deviation from put-call parity). Calls richer than
               puts predicts HIGHER returns -> predictive sign POSITIVE.
  term_slope   ATM IV(~90d) - ATM IV(~30d). Backwardation (negative slope) flags
               near-term stress; used as a risk/timing feature.
  iv_rank      percentile of current 30d ATM IV in its own trailing 252d range
               (0..1). Mean-reversion / vol-regime feature.
  vrp          variance risk premium proxy = ATM 30d IV - trailing realized vol.
               Realized-implied spread predicts the cross-section (Bali et al.).
  pc_ratio     put OI / call OI. Candidate sentiment/flow feature (sign mixed).

Everything here is pure-function and unit-testable on a synthetic chain (see
`synthetic_chain` and `_selftest` at the bottom). No network, no I/O.

A "chain" is a DataFrame with at least these columns:
  expiry (datetime64), dte (int days), right ('C'/'P'), strike (float),
  iv (float, decimal e.g. 0.32), bid, ask, volume, open_interest
plus a scalar spot price S for the underlying on that date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# chain hygiene
# --------------------------------------------------------------------------- #
def clean_chain(chain: pd.DataFrame, min_oi: int = 1) -> pd.DataFrame:
    """Drop junk rows: non-positive IV, crossed/zero markets, stale (no OI)."""
    c = chain.copy()
    c = c[(c["iv"] > 0.01) & (c["iv"] < 5.0)]
    if "bid" in c and "ask" in c:
        c = c[(c["ask"] > 0) & (c["ask"] >= c["bid"])]
    if "open_interest" in c:
        c = c[c["open_interest"].fillna(0) >= min_oi]
    return c


def _nearest_expiry(chain: pd.DataFrame, target_dte: int) -> pd.DataFrame:
    """Return the single-expiry slice whose DTE is closest to target_dte."""
    if chain.empty:
        return chain
    dtes = chain["dte"].unique()
    pick = dtes[np.argmin(np.abs(dtes - target_dte))]
    return chain[chain["dte"] == pick]


def _atm_iv(slice_: pd.DataFrame, spot: float, right: str | None = None) -> float:
    """ATM IV = IV of the option whose strike is closest to spot (optionally one
    side). Averages call+put ATM IV when right is None."""
    s = slice_ if right is None else slice_[slice_["right"] == right]
    if s.empty:
        return np.nan
    if right is None:
        out = []
        for r in ("C", "P"):
            sr = s[s["right"] == r]
            if not sr.empty:
                k = sr.iloc[(sr["strike"] - spot).abs().argmin()]
                out.append(k["iv"])
        return float(np.mean(out)) if out else np.nan
    k = s.iloc[(s["strike"] - spot).abs().argmin()]
    return float(k["iv"])


def _iv_at_moneyness(slice_: pd.DataFrame, spot: float, right: str,
                     moneyness: float) -> float:
    """IV of the `right` option nearest to strike = moneyness * spot.
    moneyness 0.95 -> 5% OTM put / 5% ITM call etc."""
    s = slice_[slice_["right"] == right]
    if s.empty:
        return np.nan
    target = moneyness * spot
    k = s.iloc[(s["strike"] - target).abs().argmin()]
    return float(k["iv"])


# --------------------------------------------------------------------------- #
# individual signals
# --------------------------------------------------------------------------- #
def iv_skew(chain: pd.DataFrame, spot: float, dte: int = 30,
            otm: float = 0.95) -> float:
    """IV(OTM put @ ~5% below spot) - IV(ATM call). Xing-Zhang-Zhao smirk."""
    sl = _nearest_expiry(chain, dte)
    iv_put = _iv_at_moneyness(sl, spot, "P", otm)
    iv_call_atm = _atm_iv(sl, spot, "C")
    return iv_put - iv_call_atm


def vol_spread(chain: pd.DataFrame, spot: float, dte: int = 30,
               band: float = 0.10) -> float:
    """OI-weighted IV(call) - IV(put) over matched strikes near the money.
    Cremers-Weinbaum put-call-parity-deviation. Positive = calls richer."""
    sl = _nearest_expiry(chain, dte)
    if sl.empty:
        return np.nan
    lo, hi = spot * (1 - band), spot * (1 + band)
    near = sl[(sl["strike"] >= lo) & (sl["strike"] <= hi)]
    calls = near[near["right"] == "C"].set_index("strike")
    puts = near[near["right"] == "P"].set_index("strike")
    common = calls.index.intersection(puts.index)
    if len(common) == 0:
        return np.nan
    w, num = 0.0, 0.0
    for k in common:
        oi = float(calls.loc[k, "open_interest"]) + float(puts.loc[k, "open_interest"])
        num += oi * (float(calls.loc[k, "iv"]) - float(puts.loc[k, "iv"]))
        w += oi
    return num / w if w > 0 else np.nan


def term_slope(chain: pd.DataFrame, spot: float,
               near: int = 30, far: int = 90) -> float:
    """ATM IV(far) - ATM IV(near). Negative = backwardation (near-term stress)."""
    return _atm_iv(_nearest_expiry(chain, far), spot) - \
           _atm_iv(_nearest_expiry(chain, near), spot)


def iv_rank(atm_iv_today: float, atm_iv_history: np.ndarray) -> float:
    """Percentile (0..1) of today's ATM IV within its trailing history."""
    h = np.asarray(atm_iv_history, float)
    h = h[np.isfinite(h)]
    if len(h) < 20 or not np.isfinite(atm_iv_today):
        return np.nan
    return float((h < atm_iv_today).mean())


def variance_risk_premium(atm_iv_today: float, realized_vol: float) -> float:
    """ATM 30d IV - trailing realized vol (both annualised decimals)."""
    if not (np.isfinite(atm_iv_today) and np.isfinite(realized_vol)):
        return np.nan
    return atm_iv_today - realized_vol


def put_call_ratio(chain: pd.DataFrame, by: str = "open_interest") -> float:
    """Sum(put `by`) / Sum(call `by`)."""
    p = chain[chain["right"] == "P"][by].fillna(0).sum()
    c = chain[chain["right"] == "C"][by].fillna(0).sum()
    return float(p / c) if c > 0 else np.nan


# --------------------------------------------------------------------------- #
# one-call aggregator
# --------------------------------------------------------------------------- #
def compute_signals(chain: pd.DataFrame, spot: float,
                    atm_iv_history: np.ndarray | None = None,
                    realized_vol: float | None = None) -> dict:
    """Compute every signal for one name on one date. Returns a flat dict.

    `atm_iv_history` (trailing 30d-ATM IVs) enables iv_rank.
    `realized_vol`  (trailing annualised RV) enables vrp.
    """
    c = clean_chain(chain)
    if c.empty:
        return {k: np.nan for k in
                ("iv_skew", "vol_spread", "term_slope", "iv_rank", "vrp",
                 "pc_ratio", "atm_iv_30d")}
    atm30 = _atm_iv(_nearest_expiry(c, 30), spot)
    return {
        "atm_iv_30d": atm30,
        "iv_skew": iv_skew(c, spot),
        "vol_spread": vol_spread(c, spot),
        "term_slope": term_slope(c, spot),
        "iv_rank": iv_rank(atm30, atm_iv_history) if atm_iv_history is not None else np.nan,
        "vrp": variance_risk_premium(atm30, realized_vol) if realized_vol is not None else np.nan,
        "pc_ratio": put_call_ratio(c),
    }


# Documented predictive sign of each signal vs forward return (+1 long high,
# -1 long low). Used by the IC harness to orient a combined score.
SIGNAL_SIGN = {
    "iv_skew": -1,      # steep smirk -> lower returns
    "vol_spread": +1,   # calls richer -> higher returns
    "term_slope": +1,   # contango healthier than backwardation
    "iv_rank": -1,      # rich vol mean-reverts / risk-off
    "vrp": +1,          # realized-implied spread premium
    "pc_ratio": -1,     # heavy put flow -> lower returns (sentiment)
}


# --------------------------------------------------------------------------- #
# synthetic chain (for unit tests / sandbox demo without market data)
# --------------------------------------------------------------------------- #
def synthetic_chain(spot: float = 100.0, base_iv: float = 0.30,
                    skew: float = 0.08, seed: int = 0) -> pd.DataFrame:
    """Build a plausible chain with a controllable put smirk.
    `skew` > 0 makes OTM puts richer than OTM calls (typical equity smirk)."""
    rng = np.random.default_rng(seed)
    rows = []
    for dte in (30, 60, 90):
        t = dte / 365.0
        for k in np.arange(0.7, 1.31, 0.05) * spot:
            m = np.log(k / spot)
            # smile: base + skew*(-m) + small convexity, plus term effect
            iv = base_iv + skew * (-m) / (0.2) * 0.2 + 0.25 * m * m + 0.01 * (dte - 30) / 60
            iv = max(0.05, iv + rng.normal(0, 0.004))
            for right in ("C", "P"):
                intrinsic = max(0.0, (spot - k) if right == "P" else (k - spot))
                px = intrinsic + 0.4 * spot * iv * np.sqrt(t)
                rows.append(dict(
                    expiry=pd.Timestamp("2026-01-01") + pd.Timedelta(days=dte),
                    dte=dte, right=right, strike=float(k), iv=float(iv),
                    bid=max(0.01, px - 0.05), ask=px + 0.05,
                    volume=int(rng.integers(0, 500)),
                    open_interest=int(rng.integers(10, 5000)),
                ))
    return pd.DataFrame(rows)


def _selftest():
    ch = synthetic_chain(skew=0.10)
    sig = compute_signals(ch, 100.0,
                          atm_iv_history=np.full(60, 0.28),
                          realized_vol=0.22)
    print("synthetic signals:")
    for k, v in sig.items():
        print(f"  {k:<12} {v:+.4f}")
    assert sig["iv_skew"] > 0, "equity smirk should give positive put-minus-call IV"
    assert sig["iv_rank"] == 1.0, "today 0.30 ATM > history 0.28 -> rank 1.0"
    assert sig["vrp"] > 0, "IV 0.30 > RV 0.22 -> positive VRP"
    print("OK: signal math sane on synthetic chain")


if __name__ == "__main__":
    _selftest()
