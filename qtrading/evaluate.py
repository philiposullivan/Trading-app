"""
Honest out-of-sample evaluation on real FNSPID price data.

What it does:
  - builds a dataset from local FNSPID price history (no network),
  - computes technical features once per row,
  - labels each row at several horizons (1, 2, 5, 10 trading days), with a target
    that scales with the horizon (a +10% move is impossible in a day but ordinary
    over two weeks, so a fixed target makes short horizons degenerate),
  - splits by TIME (train older, test the most recent slice) so there is no leak,
  - trains a Random Forest per horizon and reports out-of-sample performance,
  - simulates a single 100 euro pot trading the model's signals on the test slice.

Price/technical-only by design (no Gemini, no news) so it runs in one pass. News
features can be merged in later via the historical_news aligner.
"""

from __future__ import annotations

import math
import numpy as np
import pandas as pd

from qtrading import config
from qtrading import features as feat
from qtrading import fnspid


def horizon_specs(horizons):
    """(horizon, take_profit_pct, stop_loss_pct) scaled by sqrt(horizon)."""
    specs = []
    for h in horizons:
        tp = round(config.EVAL_TP_BASE * math.sqrt(h), 2)
        sl = round(config.EVAL_SL_BASE * math.sqrt(h), 2)
        specs.append((h, tp, sl))
    return specs


def build(tickers, specs, step=1, with_regime=False, verbose=True):
    rows = []
    maxh = max(h for h, _, _ in specs)
    cols = feat.TECH_FEATURE_COLUMNS
    for t in tickers:
        df = fnspid.load_prices(t)
        if df.empty or len(df) < 80:
            continue
        di = feat.add_indicators(df)
        high = df["High"].to_numpy(dtype=float)
        low = df["Low"].to_numpy(dtype=float)
        close = df["Close"].to_numpy(dtype=float)
        fmat = di[cols].to_numpy(dtype=float)
        ret20 = di["ret_20d"].to_numpy(dtype=float)
        dates = df.index
        for i in range(50, len(df) - maxh - 1, step):
            if not np.isfinite(ret20[i]):
                continue
            labels = {}
            ok = True
            for h, tp, sl in specs:
                lab = feat.label_from_arrays(high, low, close, i, tp, sl, h)
                if lab is None:
                    ok = False
                    break
                labels[f"target_{h}"] = lab["target_hit"]
                labels[f"pnl_{h}"] = lab["final_pnl_percentage"]
                labels[f"days_{h}"] = lab["days_to_exit"]
            if not ok:
                continue
            rec = {"date": dates[i], "ticker": t}
            rec.update(dict(zip(cols, fmat[i])))
            rec.update(labels)
            rows.append(rec)
        if verbose:
            print(f"  {t:6s} ok ({len(df)} bars)")
    out = pd.DataFrame(rows)
    if with_regime and not out.empty:
        from qtrading import market_regime
        reg = market_regime.regime_frame()
        if not reg.empty:
            reg = reg.reset_index()  # 'date' column
            out = out.sort_values("date")
            reg = reg.sort_values("date")
            out = pd.merge_asof(out, reg, on="date", direction="backward")
    return out


def _simulate(test, proba, pnl_col, days_col, threshold, stake, size=None):
    """
    Single 100-euro pot, one position at a time, greedy by date. `size` is an
    optional per-row exposure fraction (0..1); the trade then earns size*return
    and the rest of the pot stays in cash. None means full size.
    """
    order = np.argsort(test["date"].to_numpy())
    dates = test["date"].to_numpy()[order]
    pnl = test[pnl_col].to_numpy()[order]
    days = test[days_col].to_numpy()[order].astype(int)
    p = np.asarray(proba)[order]
    sz = np.ones(len(p)) if size is None else np.asarray(size, dtype=float)[order]
    cash = stake
    busy_until = None
    trades = wins = 0
    for k in range(len(dates)):
        if busy_until is not None and dates[k] <= busy_until:
            continue
        if p[k] >= threshold and sz[k] > 0:
            cash *= (1 + (pnl[k] / 100.0) * sz[k])
            trades += 1
            wins += int(pnl[k] > 0)
            busy_until = dates[k] + np.timedelta64(int(np.ceil(days[k] * 1.4)), "D")
    return cash, trades, wins


def run(tickers=None, horizons=None, step=1, verbose=True):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    tickers = [t for t in (tickers or config.EVAL_TICKERS) if fnspid.has_prices(t)]
    horizons = horizons or config.EVAL_HORIZONS
    stake = config.SIM_STAKE_EUR
    if not tickers:
        print("No FNSPID price files found. Check config.FNSPID_DIR.")
        return

    specs = horizon_specs(horizons)
    print(f"Tickers: {', '.join(tickers)}")
    print("Targets per horizon (scaled by sqrt):")
    for h, tp, sl in specs:
        print(f"  {h:2d}d: +{tp}% before -{sl}%")
    print(f"Holdout: last {config.TEST_DAYS} days.\n")

    data = build(tickers, specs, step=step, verbose=verbose)
    if data.empty:
        print("No samples built.")
        return

    feat_cols = [c for c in feat.TECH_FEATURE_COLUMNS if c in data.columns]
    data = data.dropna(subset=feat_cols)
    cutoff = data["date"].max() - pd.Timedelta(days=config.TEST_DAYS)
    print(f"\nTotal samples: {len(data)}  "
          f"(train <= {cutoff.date()}, test > {cutoff.date()})")
    print("=" * 66)

    for h, tp, sl in specs:
        yc, pnlc, daysc = f"target_{h}", f"pnl_{h}", f"days_{h}"
        d = data.dropna(subset=[yc, pnlc, daysc])
        train = d[d["date"] <= cutoff]
        test = d[d["date"] > cutoff]
        if len(train) < 100 or len(test) < 30 or train[yc].nunique() < 2:
            print(f"\nHorizon {h}d: not enough data (train {len(train)}, "
                  f"test {len(test)}). Skipped.")
            continue

        model = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=25,
            class_weight="balanced", random_state=42, n_jobs=-1)
        model.fit(train[feat_cols], train[yc].astype(int))
        proba = model.predict_proba(test[feat_cols])[:, 1]
        yte = test[yc].astype(int).values

        name = {1: "1-day", 2: "2-day", 5: "1-week", 10: "2-week"}.get(h, f"{h}-day")
        try:
            auc = roc_auc_score(yte, proba)
        except ValueError:
            auc = float("nan")
        print(f"\n--- Horizon {h} trading days ({name}, +{tp}%/-{sl}%) ---")
        print(f"  train {len(train)}, test {len(test)}, "
              f"test base hit-rate {yte.mean():.1%}, ROC-AUC {auc:.3f}")
        print(f"  {'thresh':>6} | {'trades':>6} | {'hit-rate':>8} | "
              f"{'avg pnl%':>8} | {'100e pot':>9} | win%")
        for thr in (0.50, 0.55, 0.60, 0.65):
            mask = proba >= thr
            cov = int(mask.sum())
            if cov == 0:
                print(f"  {thr:>6.2f} |   none")
                continue
            hit = yte[mask].mean()
            avg_pnl = test.loc[mask, pnlc].mean()
            pot, trades, wins = _simulate(test, proba, pnlc, daysc, thr, stake)
            winr = (wins / trades * 100) if trades else 0
            print(f"  {thr:>6.2f} | {cov:>6} | {hit:>7.1%} | {avg_pnl:>7.2f}% | "
                  f"{pot:>8.2f}e | {winr:>3.0f}%")

    print("\n" + "=" * 66)
    print("'hit-rate' = how often the target was reached before the stop, on TEST")
    print("data the model never saw. '100e pot' compounds a single 100 euro stake")
    print("through the signalled trades, one position at a time. On near-random")
    print("price data expect this to hover around break-even.")


def run_regimes(tickers=None, horizons=None, years=None, step=1, threshold=0.55,
                use_regime=True, sizing="graded", verbose=True):
    """
    Stress test across market regimes. For each test year the model is trained
    ONLY on data from before that year, then tested on that year. 'mkt avg' is the
    average per-trade move of all samples that year, a rough bull/bear/chop gauge.

    use_regime adds the SPY 30/60/100-day signals as model features.
    sizing controls exposure:
      "graded" - scale stake by the 0-3 SPY regime score (score/3),
      "gate"   - binary long-only filter (SPY above its 100-day MA),
      "none"   - always full size.
    """
    from qtrading import market_regime
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    tickers = [t for t in (tickers or config.EVAL_TICKERS) if fnspid.has_prices(t)]
    horizons = horizons or config.EVAL_HORIZONS
    years = years or config.REGIME_YEARS
    stake = config.SIM_STAKE_EUR
    specs = horizon_specs(horizons)
    if not tickers:
        print("No FNSPID price files found. Check config.FNSPID_DIR.")
        return

    has_proxy = market_regime.available()
    if not has_proxy:
        use_regime = False
        sizing = "none"
    need_regime = use_regime or sizing != "none"

    print("Regime stress test (train only on data BEFORE each test year).")
    print(f"Tickers: {', '.join(tickers)}   entry threshold: {threshold}")
    print(f"Regime features: {'on' if use_regime else 'off'}   sizing: {sizing}")
    if not has_proxy and verbose:
        print(f"(proxy {config.REGIME_PROXY} not found, running without regime)")

    data = build(tickers, specs, step=step, with_regime=need_regime, verbose=verbose)
    if data.empty:
        print("No samples built.")
        return
    feat_cols = [c for c in feat.TECH_FEATURE_COLUMNS if c in data.columns]
    if use_regime:
        feat_cols += [c for c in market_regime.REGIME_FEATURE_COLUMNS
                      if c in data.columns]
    data = data.dropna(subset=feat_cols)

    for year in years:
        ystart = pd.Timestamp(f"{year}-01-01")
        yend = pd.Timestamp(f"{year}-12-31")
        print("\n" + "=" * 66)
        print(f"TEST YEAR {year}")
        for h, tp, sl in specs:
            yc, pnlc, daysc = f"target_{h}", f"pnl_{h}", f"days_{h}"
            d = data.dropna(subset=[yc, pnlc, daysc])
            train = d[d["date"] < ystart]
            test = d[(d["date"] >= ystart) & (d["date"] <= yend)]
            if len(train) < 200 or len(test) < 30 or train[yc].nunique() < 2:
                print(f"  {h:2d}d: insufficient data "
                      f"(train {len(train)}, test {len(test)})")
                continue
            model = RandomForestClassifier(
                n_estimators=300, max_depth=8, min_samples_leaf=25,
                class_weight="balanced", random_state=42, n_jobs=-1)
            model.fit(train[feat_cols], train[yc].astype(int))
            proba = model.predict_proba(test[feat_cols])[:, 1]
            # AUC measures ranking on the raw scores; sizing only affects exposure.
            if sizing == "graded" and "spy_regime_score" in test.columns:
                size = test["spy_regime_score"].fillna(0).to_numpy() / 3.0
            elif sizing == "gate" and "spy_bull" in test.columns:
                size = test["spy_bull"].fillna(0).to_numpy().astype(float)
            else:
                size = np.ones(len(test))
            yte = test[yc].astype(int).values
            mkt = test[pnlc].mean()
            try:
                auc = roc_auc_score(yte, proba)
            except ValueError:
                auc = float("nan")
            mask = (proba >= threshold) & (size > 0)
            cov = int(mask.sum())
            if cov == 0:
                print(f"  {h:2d}d  base {yte.mean():4.1%}  AUC {auc:.2f}  "
                      f"mkt {mkt:+5.2f}%  | no trades")
                continue
            hit = yte[mask].mean()
            pot, trades, wins = _simulate(test, proba, pnlc, daysc, threshold,
                                          stake, size=size)
            winr = (wins / trades * 100) if trades else 0
            print(f"  {h:2d}d  base {yte.mean():4.1%}  AUC {auc:.2f}  "
                  f"mkt {mkt:+5.2f}%  | {trades:3d} trades  hit {hit:4.1%}  "
                  f"100e->{pot:6.2f}e  win {winr:3.0f}%")

    print("\n" + "=" * 66)
    print("Read: if AUC stays > 0.5 and the pot holds up in 2022 (bear) and the")
    print("chop years, the features carry real signal. If it only works when")
    print("'mkt' is strongly positive, the model is just riding the bull market.")


def leakage_test(tickers=None, horizon=5, test_year=2023, step=1, verbose=True):
    """
    Audit whether the out-of-sample AUC is real signal or an artifact.

    Runs four fits on the same horizon/test-year and compares test AUC:
      baseline     - normal time split.
      purged       - drop training rows whose forward window overlaps the test
                     start (an embargo gap), removing boundary bleed.
      permuted     - shuffle the TRAIN labels. A clean pipeline MUST fall to
                     ~0.50 here. If it stays high, something leaks.
      non_overlap  - rebuild sampling every `horizon` days so forward windows do
                     not share data, removing daily autocorrelation.
    """
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    tickers = [t for t in (tickers or config.EVAL_TICKERS) if fnspid.has_prices(t)]
    if not tickers:
        print("No FNSPID price files found.")
        return
    specs = horizon_specs([horizon])
    h, tp, sl = specs[0]
    yc = f"target_{h}"
    fc = feat.TECH_FEATURE_COLUMNS
    ystart = pd.Timestamp(f"{test_year}-01-01")
    yend = pd.Timestamp(f"{test_year}-12-31")

    def fit_auc(tr_X, tr_y, te_X, te_y):
        if len(np.unique(tr_y)) < 2 or len(np.unique(te_y)) < 2:
            return float("nan")
        m = RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=25,
            class_weight="balanced", random_state=42, n_jobs=-1)
        m.fit(tr_X, tr_y)
        return roc_auc_score(te_y, m.predict_proba(te_X)[:, 1])

    print(f"Leakage audit: horizon {h}d (+{tp}%/-{sl}%), test year {test_year}")
    print(f"Tickers: {', '.join(tickers)}\n")

    data = build(tickers, specs, step=step, verbose=verbose).dropna(subset=fc + [yc])
    test = data[(data["date"] >= ystart) & (data["date"] <= yend)]
    train = data[data["date"] < ystart]
    te_X, te_y = test[fc], test[yc].astype(int)

    auc_base = fit_auc(train[fc], train[yc].astype(int), te_X, te_y)

    embargo = pd.Timedelta(days=int(np.ceil(h * 1.5)) + 3)
    trainp = data[data["date"] < (ystart - embargo)]
    auc_purge = fit_auc(trainp[fc], trainp[yc].astype(int), te_X, te_y)

    rng = np.random.default_rng(0)
    ytr_shuf = train[yc].astype(int).to_numpy().copy()
    rng.shuffle(ytr_shuf)
    auc_perm = fit_auc(train[fc], ytr_shuf, te_X, te_y)

    data2 = build(tickers, specs, step=h, verbose=False).dropna(subset=fc + [yc])
    tr2 = data2[data2["date"] < ystart]
    te2 = data2[(data2["date"] >= ystart) & (data2["date"] <= yend)]
    auc_nonov = (fit_auc(tr2[fc], tr2[yc].astype(int), te2[fc], te2[yc].astype(int))
                 if len(te2) >= 30 else float("nan"))

    print("  test     | AUC   | what a clean result looks like")
    print(f"  baseline | {auc_base:.3f} | the number we are auditing")
    print(f"  purged   | {auc_purge:.3f} | ~ baseline  (boundary bleed removed)")
    print(f"  permuted | {auc_perm:.3f} | ~ 0.50      (labels shuffled)")
    print(f"  nonoverl | {auc_nonov:.3f} | ~ baseline  (no sample overlap)")
    print("\nVerdict:")
    if not np.isnan(auc_perm) and auc_perm > 0.6:
        print("  FAIL: permuted AUC is high -> the pipeline leaks. Investigate.")
    elif (not np.isnan(auc_purge) and not np.isnan(auc_nonov)
          and auc_purge > 0.6 and auc_nonov > 0.6):
        print("  PASS: permuted ~0.5 and signal survives purge + non-overlap.")
        print("  The AUC looks like real, leak-free signal (for this regime).")
    else:
        print("  MIXED: signal weakened under purge/non-overlap. Some of the")
        print("  baseline AUC was overlap/boundary inflation. Treat with caution.")


if __name__ == "__main__":
    run()
