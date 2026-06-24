import yfinance as yf
import pandas as pd
ALL = ['AAPL', 'MSFT', 'NVDA', 'KO', 'JNJ', 'XOM', 'GOOGL', 'AMZN', 'META',
       'JPM', 'BAC', 'UNH', 'PG', 'WMT', 'CVX', 'CAT', 'HON',
       'XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB',
       'XLRE', 'XLC', 'SPY']
p = yf.download(ALL, start='2021-04-01', end='2026-06-19',
                group_by='column', auto_adjust=False, progress=False)
print('full index:', p.index.min(), p.index.max(), p.shape)
sub = p.xs('SPY', axis=1, level=1)
print('SPY sub before dropna:', sub.shape, 'first:', sub.index.min())
sub2 = sub.dropna(how='all')
print('SPY sub after dropna:', sub2.shape, 'first:', sub2.index.min(),
      'last:', sub2.index.max())
adj = sub2['Adj Close'] if 'Adj Close' in sub2.columns else sub2['Close']
print('adj head:', adj.head(3).values, 'adj tail:', adj.tail(3).values)
print('Adj Close == Close?', (sub2['Adj Close'] == sub2['Close']).all())
