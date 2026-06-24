"""
Command-line entry point.

Examples
--------
  python main.py demo            # offline end-to-end smoke test (no keys needed)
  python main.py backtest        # build technical dataset from price history
  python main.py historical      # align Kaggle/FNSPID news CSV (or mock) + label
  python main.py alpha           # pull Alpha Vantage news by date range + label
  python main.py yfnews          # snapshot current yfinance headlines (forward seed)
  python main.py fnspidnews      # extract FNSPID news for the watchlist + label
  python main.py evaluate        # real out-of-sample test + 100 euro simulation
  python main.py regime          # stress test across bear/chop/bull years
  python main.py train           # train the Random Forest on trades_log.csv
  python main.py status          # show dataset + API-usage summary

Common flags: --tickers AAPL,BTC-USD   --synthetic   --max-samples 500
"""

from __future__ import annotations

import argparse
import sys

from qtrading import config


def _tickers(args):
    if args.tickers:
        return [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    return list(config.WATCHLIST.keys())


def cmd_demo(args):
    from qtrading import backtest
    from qtrading import historical_news
    from qtrading import train_model
    print("=== DEMO (offline, synthetic data, no API calls) ===\n")
    # Use a reachable target so the smoke test shows a learnable signal.
    config.TAKE_PROFIT_PCT, config.STOP_LOSS_PCT, config.HORIZON_DAYS = 6.0, 6.0, 10
    print(f"(demo label rule: +{config.TAKE_PROFIT_PCT:.0f}% within "
          f"{config.HORIZON_DAYS}d before -{config.STOP_LOSS_PCT:.0f}%)")
    # Start from a clean slate so the base rate reflects only this run.
    for f in (config.TRAINING_CSV, config.HISTORICAL_NEWS_CSV):
        try:
            f.unlink()
        except FileNotFoundError:
            pass
    demo_tickers = list(config.WATCHLIST.keys())[:6]
    print("\n[1/3] Backtest on synthetic price history:")
    backtest.run(tickers=demo_tickers, force_synthetic=True)
    print("\n[2/3] Historical news alignment (mock news, local extractor):")
    historical_news.run(force_synthetic=True, use_llm=False, max_samples=400)
    print("\n[3/3] Train Random Forest:")
    train_model.run()
    print("\nDemo complete. Inspect data/trades_log.csv.")


def cmd_backtest(args):
    from qtrading import backtest
    backtest.run(tickers=_tickers(args), force_synthetic=args.synthetic)


def cmd_historical(args):
    from qtrading import historical_news
    historical_news.run(force_synthetic=args.synthetic, max_samples=args.max_samples)


def cmd_alpha(args):
    from qtrading import alpha_vantage_news
    from qtrading import historical_news
    if not config.has_alphavantage():
        print("No ALPHAVANTAGE_API_KEY in .env. Add one or use 'historical'/'backtest'.")
        return
    print("Pulling Alpha Vantage news (rate-limited to the free tier)...")
    news_df = alpha_vantage_news.fetch_watchlist(_tickers(args))
    if news_df.empty:
        print("No articles returned (check key / daily cap).")
        return
    historical_news.run(news_df=news_df, source="alpha_vantage",
                        max_samples=args.max_samples)


def cmd_yfnews(args):
    from qtrading import data_ingest
    from qtrading import historical_news
    news_df = data_ingest.news_dataframe(_tickers(args), force_synthetic=args.synthetic)
    historical_news.run(news_df=news_df, source="yfinance_live",
                        max_samples=args.max_samples)


def cmd_train(args):
    from qtrading import train_model
    train_model.run()


def cmd_status(args):
    from qtrading import gemini_features
    from qtrading import alpha_vantage_news
    print("=== Status ===")
    print(f"Gemini key:        {'set' if config.has_api_key() else 'MISSING'}"
          f"   model={config.GEMINI_MODEL}")
    print(f"Alpha Vantage key: {'set' if config.has_alphavantage() else 'not set'}")
    print(f"Gemini calls today: {gemini_features.calls_made_today()}/{config.DAILY_CALL_CAP}")
    print(f"Alpha Vantage calls today: {alpha_vantage_news.calls_made_today()}"
          f"/{config.AV_DAILY_CALL_CAP}")
    print(f"Label rule: +{config.TAKE_PROFIT_PCT:.0f}% within {config.HORIZON_DAYS}d "
          f"before -{config.STOP_LOSS_PCT:.0f}%")

    if not config.TRAINING_CSV.exists():
        print("\nNo trades_log.csv yet. Run 'python main.py demo' to create one.")
        return
    import pandas as pd
    df = pd.read_csv(config.TRAINING_CSV)
    print(f"\ntrades_log.csv: {len(df)} rows")
    if "target_hit" in df.columns and len(df):
        th = pd.to_numeric(df["target_hit"], errors="coerce")
        print(f"  target_hit=1: {int(th.sum())} ({th.mean():.1%})")
    if "source" in df.columns:
        print("  by source:")
        for s, c in df["source"].value_counts().items():
            print(f"    {s:20s} {c}")


def _tee_run(fn, path):
    """Run fn() while also saving everything it prints to a report file."""
    import sys
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        class _T:
            def write(self, x):
                sys.__stdout__.write(x)
                f.write(x)
            def flush(self):
                sys.__stdout__.flush()
                f.flush()
        old = sys.stdout
        sys.stdout = _T()
        try:
            fn()
        finally:
            sys.stdout = old
    print(f"\n(report saved to {path})")


def cmd_evaluate(args):
    from qtrading import evaluate
    tickers = _tickers(args) if args.tickers else None
    _tee_run(lambda: evaluate.run(tickers=tickers, step=1),
             config.DATA_DIR / "eval_report.txt")


def cmd_regime(args):
    from qtrading import evaluate
    tickers = _tickers(args) if args.tickers else None
    _tee_run(lambda: evaluate.run_regimes(tickers=tickers, step=1),
             config.DATA_DIR / "regime_report.txt")


def cmd_leaktest(args):
    from qtrading import evaluate
    tickers = _tickers(args) if args.tickers else None
    _tee_run(lambda: evaluate.leakage_test(tickers=tickers, horizon=5,
                                           test_year=2023, step=1),
             config.DATA_DIR / "leakage_report.txt")


def cmd_fnspidnews(args):
    import pandas as pd
    from qtrading import fnspid
    from qtrading import historical_news
    tickers = _tickers(args)
    print("Extracting FNSPID news (one full pass over the ~23GB archive)...")
    out = fnspid.extract_news(tickers)
    if not out:
        print("No matching headlines found.")
        return
    news_df = pd.read_csv(out)
    historical_news.run(news_df=news_df, source="fnspid_news",
                        max_samples=args.max_samples)


COMMANDS = {
    "demo": cmd_demo, "backtest": cmd_backtest, "historical": cmd_historical,
    "alpha": cmd_alpha, "yfnews": cmd_yfnews, "fnspidnews": cmd_fnspidnews,
    "evaluate": cmd_evaluate, "regime": cmd_regime, "leaktest": cmd_leaktest,
    "train": cmd_train, "status": cmd_status,
}


def main():
    parser = argparse.ArgumentParser(
        description="Multimodal LLM paper-trading data tool")
    parser.add_argument("command", choices=list(COMMANDS.keys()),
                        help="what to run")
    parser.add_argument("--tickers",
                        help="comma-separated override, e.g. AAPL,BTC-USD")
    parser.add_argument("--synthetic", action="store_true",
                        help="force synthetic offline data (no network)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="cap number of news samples processed")
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
