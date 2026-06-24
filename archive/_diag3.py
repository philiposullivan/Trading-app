import fnspid
df = fnspid.load_prices("SPY", adjusted=True)
print("SPY range:", df.index.min(), "->", df.index.max())
print("Rows:", len(df))
