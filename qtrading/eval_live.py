import warnings
warnings.filterwarnings('ignore')
import joblib
import pandas as pd
import numpy as np
from qtrading import features as feat
from qtrading import gemini_features as gem

print("=== LIVE INFERENCE TEST WITH FULL FEATURES (NO TRAINING) ===")

REGIME_FEATURE_COLUMNS = [
    "spy_ret_30", "spy_ret_60", "spy_ret_100",
    "spy_above_ma30", "spy_above_ma60", "spy_above_ma100",
    "spy_regime_score",
]

# 1. Load Model
try:
    loaded = joblib.load('data/random_forest.joblib')
    if isinstance(loaded, dict):
        model = loaded.get('model') or loaded.get('clf')
        # Updated to check for 'columns' first
        expected_cols = loaded.get('columns') or loaded.get('features') or loaded.get('feature_columns') or loaded.get('feature_names')
    else:
        model = loaded
        expected_cols = model.feature_names_in_
    print(f"✔ Model loaded. Expecting {len(expected_cols)} features.")
except Exception as e:
    print(f"Failed to load model: {e}")
    exit()

# 2. Load Data
df_raw = pd.read_csv('data/live_prices_raw.csv', header=[0, 1], index_col=0, parse_dates=True)
df_news = pd.read_csv('data/live_news.csv')
df_news['datetime'] = pd.to_datetime(df_news['datetime'])

# 3. Calculate SPY Regimes
spy_close = df_raw.xs("SPY", axis=1, level=1)["Close"].astype(float)
regime_df = pd.DataFrame(index=df_raw.index)
regime_df["spy_ret_30"] = spy_close.pct_change(30) * 100
regime_df["spy_ret_60"] = spy_close.pct_change(60) * 100
regime_df["spy_ret_100"] = spy_close.pct_change(100) * 100
regime_df["spy_above_ma30"] = (spy_close > spy_close.rolling(30).mean()).astype(int)
regime_df["spy_above_ma60"] = (spy_close > spy_close.rolling(60).mean()).astype(int)
regime_df["spy_above_ma100"] = (spy_close > spy_close.rolling(100).mean()).astype(int)
regime_df["spy_regime_score"] = regime_df[["spy_above_ma30", "spy_above_ma60", "spy_above_ma100"]].sum(axis=1)

tickers = ["AAPL", "MSFT", "NVDA", "KO", "JNJ", "XOM"]
horizon, tp_pct, sl_pct = 5, 5.59, 4.47
threshold = 0.55

results = []
live_signals = []

# DIAGNOSTIC TRACKERS
total_evaluations = 0
all_probabilities = []
news_days_found = 0
ticker_diagnostics = {}

for t in tickers:
    if t not in df_raw.columns.levels[1]: continue
    
    df_t = df_raw.xs(t, axis=1, level=1).copy().dropna(how='all')
    df_ind = feat.add_indicators(df_t)
    
    ticker_probs = []
    
    start_idx = max(50, len(df_ind) - 15)
    for i in range(start_idx, len(df_ind)):
        if not feat.features_ready(df_ind, i): continue
            
        date = df_ind.index[i].date()
        tech_feat = feat.feature_row(df_ind, i)
        
        # Match news
        t_news = df_news[(df_news['ticker'] == t) & (df_news['datetime'].dt.date == date)]
        headlines = list(t_news['headline'].astype(str))
        
        if headlines:
            news_days_found += 1
            local_extracted = gem.local_extract("\n".join(headlines))
            sentiment_map = {"bullish": 1.0, "neutral": 0.0, "bearish": -1.0}
            sentiment_num = sentiment_map.get(local_extracted["news_sentiment"], 0.0)
            
            news_feat = {
                "confident_word_count": float(local_extracted["confident_word_count"]),
                "hesitant_word_count": float(local_extracted["hesitant_word_count"]),
                "shock_events_mentioned": float(local_extracted["shock_events_mentioned"]),
                "news_volume_24h": float(len(headlines)),
                "news_sentiment": sentiment_num,
                "av_sentiment_score": 0.0
            }
        else:
            news_feat = {
                "confident_word_count": 0.0, "hesitant_word_count": 0.0,
                "shock_events_mentioned": 0.0, "news_volume_24h": 0.0,
                "news_sentiment": 0.0, "av_sentiment_score": 0.0
            }
            
        if df_ind.index[i] in regime_df.index:
            regime_row = regime_df.loc[df_ind.index[i]]
            reg_feat = {col: float(regime_row[col]) for col in REGIME_FEATURE_COLUMNS if col in regime_df.columns}
        else:
            reg_feat = {col: 0.0 for col in REGIME_FEATURE_COLUMNS}
            
        all_feat = {}
        all_feat.update(tech_feat)
        all_feat.update(news_feat)
        all_feat.update(reg_feat)
        
        x_df = pd.DataFrame([all_feat]).reindex(columns=expected_cols, fill_value=0.0)
        
        prob = model.predict_proba(x_df)[0, 1]
        signal = 1 if prob >= threshold else 0
        
        total_evaluations += 1
        all_probabilities.append(prob)
        ticker_probs.append(prob)
        
        if i + horizon < len(df_ind):
            label = feat.label_at(df_ind, i, tp_pct, sl_pct, horizon)
            pnl = label['final_pnl_percentage'] if label else 0.0
            results.append((date, t, prob, signal, pnl))
        elif signal == 1:
            live_signals.append((date, t, prob))
            
    if ticker_probs:
        ticker_diagnostics[t] = {
            "avg_prob": np.mean(ticker_probs),
            "max_prob": np.max(ticker_probs)
        }

# Print Diagnostics First
print("\n================ DIAGNOSTIC REPORT ================")
print(f"Total rows evaluated across all tickers: {total_evaluations}")
print(f"Total days where active news was matched: {news_days_found}")
if all_probabilities:
    print(f"Highest probability seen anywhere: {max(all_probabilities):.4f}")
    print(f"Average probability seen anywhere: {np.mean(all_probabilities):.4f}")
print("\nBreakdown by Ticker:")
for ticker, stats in ticker_diagnostics.items():
    print(f"  {ticker:<5} | Avg Prob: {stats['avg_prob']:.4f} | Max Prob: {stats['max_prob']:.4f}")
print("===================================================\n")