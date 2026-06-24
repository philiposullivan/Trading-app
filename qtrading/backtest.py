"""
Pure-price backtest: turns historical daily candles into a large labelled
dataset of technical features. No API key and no news needed, so this is the
fastest way to get thousands of rows to train a first Random Forest.

News word-count columns are left blank here; they are filled by the historical
news aligner and the live collector.
"""

from __future__ import annotations

from qtrading import config
from qtrading import data_ingest
from qtrading import features
from qtrading import store


def run(tickers=None, force_synthetic=False, verbose=True):
    tickers = tickers or list(config.WATCHLIST.keys())
    all_rows = []

    for ticker in tickers:
        category = config.category_for(ticker)
        df = data_ingest.get_history(
            ticker, period=config.BACKTEST_PERIOD, interval="1d",
            force_synthetic=force_synthetic,
        )
        if df.empty or len(df) < 70:
            if verbose:
                print(f"  {ticker:9s} skipped (insufficient history)")
            continue

        df_ind = features.add_indicators(df)
        rows_for_ticker = 0
        positives = 0
        last_i = len(df) - config.HORIZON_DAYS - 1

        for i in range(50, last_i + 1, config.BACKTEST_STEP_DAYS):
            if not features.features_ready(df_ind, i):
                continue
            label = features.label_at(df, i, config.TAKE_PROFIT_PCT,
                                      config.STOP_LOSS_PCT, config.HORIZON_DAYS)
            if label is None:
                continue
            tech = features.feature_row(df_ind, i)
            ts = df.index[i].strftime("%Y-%m-%d")
            row = features.assemble_row(ts, ticker, category,
                                        "backtest_technical", tech, label)
            all_rows.append(row)
            rows_for_ticker += 1
            positives += label["target_hit"]

        if verbose:
            rate = (positives / rows_for_ticker * 100) if rows_for_ticker else 0
            print(f"  {ticker:9s} {rows_for_ticker:5d} rows  "
                  f"target_hit={positives:4d} ({rate:4.1f}%)")

    written = store.append_rows(all_rows)
    if verbose:
        print(f"\nWrote {written} rows -> {config.TRAINING_CSV}")
    return written


if __name__ == "__main__":
    run()
