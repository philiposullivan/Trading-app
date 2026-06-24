import yfinance as yf
TICKERS = ['AAPL', 'SPY', 'XLRE', 'XLC', 'XLB']
price = yf.download(TICKERS, start='2018-01-01', end='2026-06-19',
                    group_by='column', auto_adjust=False, progress=False)
print('Full price shape:', price.shape, 'index:',
      price.index.min(), 'to', price.index.max())
for t in TICKERS:
    sub = price.xs(t, axis=1, level=1)
    p = sub.dropna(how='all')
    print(t, 'first:', p.index.min(), 'last:', p.index.max(), 'rows:', len(p))
