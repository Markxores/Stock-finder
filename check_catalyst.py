import sys
import pandas as pd
import yfinance as yf

# TEMPORARY CHECK: shows what Yahoo sends for analyst upgrades/downgrades.
# It changes nothing. Run it with:   python check_catalyst.py
# Or pick your own stocks:           python check_catalyst.py AAPL JPM

symbols = [s.upper() for s in sys.argv[1:]] or ["AAPL", "MSFT", "NVDA", "JPM", "XOM", "TSLA"]
print("yfinance", yf.__version__, "| pandas", pd.__version__)
cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)

for symbol in symbols:
    print("\n" + "=" * 60)
    print(symbol)
    try:
        data = yf.Ticker(symbol).upgrades_downgrades
    except Exception as e:
        print("ERROR:", type(e).__name__, str(e)[:200])
        continue

    if data is None:
        print("Yahoo sent: None")
        continue
    if data.empty:
        print("Yahoo sent: an empty table")
        continue

    index = data.index
    if getattr(index, "tz", None) is None:
        index = index.tz_localize("UTC")
    recent = data[index >= cutoff]

    print("Rows in total:", len(data), "| Newest date:", str(data.index.max())[:19])
    print("Rows in the last 14 days:", len(recent))
    print("Columns:", list(data.columns))
    if "Action" in data.columns:
        print("Action values (all rows):", sorted(map(str, data["Action"].unique())))
    print("Newest 5 rows:")
    print(data.sort_index(ascending=False).head(5).to_string())