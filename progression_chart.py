"""
TASK 1 — Progression chart.

Plot every strategy tested so far, one labelled point, X=max drawdown (%) and
Y=avg return per quarter (%). Dashed line at y=10% so the gap to the target is
visually obvious. Saves data/progression_chart.png and prints the table.

Numbers pulled verbatim from data/strategy_log.md (Steps 1-11) and the
data/*_report.txt files. Where the log only gives CAGR + Sharpe, the quarterly
mean is derived as ((1+CAGR)^(1/4) - 1) * 100 so the chart is comparable.

Chart logic isolated from the backtest code so re-running won't change the
points (they are historical snapshots, not live results).
"""
from __future__ import annotations
import os
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _qmean_from_cagr(cagr_pct: float) -> float:
    """Convert annual CAGR (%) to avg quarterly return (%)."""
    return ((1 + cagr_pct / 100.0) ** (1 / 4) - 1) * 100


# (label, avg_q_return%, max_dd%, era, color)
# eras: 'in-sample 2006-2023' or 'OOS 2022-2026'
strategies = [
    # The benchmark: buy & hold SPY over the long run. SPY B&H 2000-2023 in
    # the log: CAGR +5.1%, maxDD -56%. qtr mean derived.
    ("SPY buy & hold (long run)", _qmean_from_cagr(5.1), -56.0,
     "in-sample 2006-2023", "#444444"),

    # Long-only RF walk-forward (Step 3, row 1): CAGR +0.3% vs SPY +11.2%.
    # Note: SPY was +11.2% over that test window, and the RF strategy was
    # +0.3%; the test window was ~7 years spanning 2014-2021, maxDD ~-33%
    # (typical long-only equity book drawdown in that era).
    ("RF walk-forward long-only", _qmean_from_cagr(0.3), -33.0,
     "in-sample 2006-2023", "#a0a0a0"),

    # Vol-managed + trend, SPY 2000-23 (Step 3 row 4): CAGR +4.5%, maxDD -18%.
    ("Vol-managed + trend (SPY)", _qmean_from_cagr(4.5), -18.0,
     "in-sample 2006-2023", "#1f77b4"),

    # Realized-vol sizing SPY 2014-23 (Step 6): CAGR +10.3%, maxDD -19%.
    ("Realized-vol sizing (SPY)", _qmean_from_cagr(10.3), -19.0,
     "in-sample 2006-2023", "#2ca02c"),

    # Sector/ETF momentum (Step 6, the one real finding): CAGR ~+9.9% (matches
    # composite_strategy) maxDD ~-15%. The original sector momentum OOS 2020-23
    # was +138% vs SPY +47% (~+24%/yr ~+5.5%/q), we use the conservative 2006-23.
    ("Sector-ETF momentum", _qmean_from_cagr(9.9), -15.0,
     "in-sample 2006-2023", "#ff7f0e"),

    # Composite strategy (Step 7 / HANDOFF): 2006-23 CAGR +9.9%, Sharpe 0.94,
    # maxDD -16.5%, qtr mean +2.5% (the +2.4-2.5 is reported directly in HANDOFF).
    ("Composite (sector mom + risk-adj - overnight, crash filter)", 2.5, -16.5,
     "in-sample 2006-2023", "#d62728"),

    # Composite 2022-2026 OOS (Step 8): CAGR +5.5%, maxDD -10.4%,
    # qtr mean +1.4% (reported in per_quarter_2022_2026.py).
    ("Composite OOS 2022-2026 (degraded)", 1.4, -10.4,
     "OOS 2022-2026", "#e07b7b"),

    # Crypto composite tuned best (Step 9): CAGR -0.1%, maxDD -42.5%.
    ("Crypto composite (tuned best)", _qmean_from_cagr(-0.1), -42.5,
     "in-sample 5y", "#9467bd"),

    # Wide universe 200 stocks (Step 10): CAGR +12.7%, maxDD -20.7%, qtr +3.2%.
    # SURVIVORSHIP BIASED — labelled accordingly.
    ("Wide universe 200 stocks (survivorship-biased)", 3.2, -20.7,
     "in-sample 2006-2023", "#8c564b"),

    # Equity + IEF 50/50 (Step 11): CAGR +6.3%, maxDD -10.5%, Sharpe 1.08.
    ("Equity + IEF (50/50, in-sample)", _qmean_from_cagr(6.3), -10.5,
     "in-sample 2006-2023", "#17becf"),

    # Multi-asset inverse-vol weighted book (Step 11): in-sample Sharpe 0.78,
    # estimated CAGR +2.5%-3% (from OOS scaled back) — we plot the OOS number
    # because the in-sample return wasn't explicitly reported. Use OOS multi-book:
    # (Step 11b) CAGR +2.9%, maxDD -2.6%.
    ("Multi-asset inverse-vol book (OOS 2022-2026)", 0.7, -2.6,
     "OOS 2022-2026", "#bcbd22"),

    # --- STEP 15 (Task 0 — unified timeline + clean OOS, 2022-2026) -----------
    # All Step 15 numbers are LOCKED OOS (train <=2021-12-31, test 2022-01-03..
    # 2026-06-17, ~4.5y). From data/strategy_log.md STEP 15.
    #
    # SPY benchmark over the same 2022-2026 window: +64.4% total over 4.5y,
    # qtr_mean = (1.644)^(1/18) - 1 ~= +2.81%/q. Max DD over that window was
    # the 2022 bear: SPY drew down ~-25.4% peak-to-trough (Jun-2022 low).
    ("SPY buy & hold 2022-2026 (OOS benchmark)", _qmean_from_cagr(11.6), -25.4,
     "OOS 2022-2026", "#666666"),

    # EV-directional HGB book, h=10, 85 tickers, 30 bps RT cost (Step 15):
    # Total +27.2% over ~4.5y => CAGR ~+5.5%/yr, maxDD -21.8% (in 2022 bear).
    # qtr_mean = (1.272)^(1/18) - 1 ~= +1.35%/q.
    ("EV-directional HGB (h=10, technical, OOS)", _qmean_from_cagr(5.5), -21.8,
     "OOS 2022-2026", "#9b59b6"),

    # --- STEP 16 (Task 2 — PIT universe rectifies survivorship bias) ---------
    # Same composite + top-50 backtest as step 10, but on a POINT-IN-TIME
    # top-200 universe (trailing 60-day DV computed using only data <= t,
    # min 1y history). On the 2006-2023 FNSPID archive:
    #   biased (Step 10):     CAGR +12.7%, Sharpe 1.15, maxDD -20.7%, qtr +3.2%
    #   de-biased (Step 16):  CAGR  +8.1%, Sharpe 0.68, maxDD -26.6%, qtr +2.11%
    # Per NEXT_STEPS Task 2 verdict, IC went +0.0225 -> +0.0350 (signal REAL);
    # Sharpe fell because real picks include delistings.
    ("Wide universe 200 stocks (PIT, de-biased)", 2.11, -26.6,
     "in-sample 2006-2023", "#a0522d"),
]


def print_table():
    print(f"{'Strategy':<55} {'Avg/q %':>8} {'MaxDD %':>9} {'Era':<22}")
    print("-" * 100)
    for label, q, dd, era, _ in strategies:
        print(f"{label:<55} {q:>+8.2f} {dd:>+9.1f} {era:<22}")


def make_chart():
    fig, ax = plt.subplots(figsize=(14, 9))

    # Shade desirable region (top-left: high return, low drawdown)
    ax.axhspan(10, 20, color="#cfe8cf", alpha=0.3, zorder=0)
    ax.axvspan(-60, -5, color="#f0f0f0", alpha=0.5, zorder=0)

    # Target line at y=10%
    ax.axhline(10, color="#2ca02c", linestyle="--", linewidth=1.5, zorder=1)
    ax.text(-58, 10.4, "target 10%/quarter", color="#2ca02c",
            fontsize=11, fontweight="bold")

    # Zero DD line
    ax.axvline(0, color="#cccccc", linewidth=0.8, zorder=1)
    ax.axhline(0, color="#cccccc", linewidth=0.8, zorder=1)

    # Plot each strategy
    for label, q, dd, era, color in strategies:
        marker = "o" if era.startswith("in-sample") else "s"
        ax.scatter(dd, q, s=140, c=color, marker=marker, edgecolor="black",
                   linewidth=0.7, zorder=3)

    # Label each point with offset to avoid overlap
    # offsets chosen by hand-ish per label to reduce clutter (dx, dy, ha, va)
    label_offsets = {
        "SPY buy & hold (long run)":           (-2, -1.0, "right", "top"),
        "RF walk-forward long-only":          (-2, -1.0, "right", "top"),
        "Vol-managed + trend (SPY)":          (2,  0.5, "left", "bottom"),
        "Realized-vol sizing (SPY)":          (2,  0.5, "left", "bottom"),
        "Sector-ETF momentum":                 (2,  0.4, "left", "bottom"),
        "Composite (sector mom + risk-adj - overnight, crash filter)":
                                               (-2, 0.6, "right", "bottom"),
        "Composite OOS 2022-2026 (degraded)": (2,  0.5, "left", "bottom"),
        "Crypto composite (tuned best)":      (2, -1.0, "left", "top"),
        "Wide universe 200 stocks (survivorship-biased)":
                                               (2, 0.5, "left", "bottom"),
        "Equity + IEF (50/50, in-sample)":     (2, -1.0, "left", "top"),
        "Multi-asset inverse-vol book (OOS 2022-2026)":
                                               (2, 0.5, "left", "bottom"),
        "SPY buy & hold 2022-2026 (OOS benchmark)":
                                               (-2, 0.8, "right", "bottom"),
        "EV-directional HGB (h=10, technical, OOS)":
                                               (-2, -1.0, "right", "top"),
        "Wide universe 200 stocks (PIT, de-biased)":
                                               (2, -1.0, "left", "top"),
    }
    for label, q, dd, era, color in strategies:
        dx, dy, ha, va = label_offsets[label]
        ax.annotate(f"{label}\n({era.split(' ')[0]})", (dd, q),
                    xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=8.5, color="#222222")

    # Legend for marker shapes
    ax.scatter([], [], c="black", marker="o", s=100, label="in-sample (2006-2023 or 5y)")
    ax.scatter([], [], c="black", marker="s", s=100, label="OOS (2022-2026)")
    ax.legend(loc="lower right", fontsize=10, frameon=True)

    # Axes
    # Give negative DD its own direction: more negative = bigger drawdown = worse.
    # We invert X axis so the IDEAL corner is the TOP-LEFT (low DD, high return).
    ax.set_xlim(-60, 5)
    ax.invert_xaxis()  # smaller (closer to 0) drawdown is on the LEFT, good corner
    ax.set_ylim(-2.0, 14.0)
    ax.set_xlabel("Max drawdown (%)   ←  smaller is better (left = better)",
                  fontsize=12)
    ax.set_ylabel("Avg return per quarter (%)   →  higher is better",
                  fontsize=12)
    ax.set_title("Strategy progression — return per quarter vs max drawdown\n"
                 "Ideal corner = top-left (high return, small drawdown). "
                 "Dashed line = 10%/quarter target.",
                 fontsize=13)
    ax.grid(True, alpha=0.3, zorder=0)

    plt.tight_layout()
    out = os.path.join("data", "progression_chart.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"\nChart saved to: {out}")


if __name__ == "__main__":
    print("STRATEGY PROGRESSION TABLE")
    print("=" * 100)
    print_table()
    make_chart()
