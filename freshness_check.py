import sys
import pandas as pd
import yfinance as yf

# TEMPORARY CHECK: how fresh is each kind of Yahoo data?
# Changes nothing. Terminal:  python freshness_check.py NVDA JPM
# (the hosted app uses the same code through pages/freshness_page.py)


def _try(function):
    try:
        return function()
    except Exception as e:
        return f"ERROR {type(e).__name__}: {str(e)[:60]}"


def collect(symbols):
    rows = []
    for symbol in symbols:
        t = yf.Ticker(symbol)
        row = {"Ticker": symbol}

        row["Last price date"] = _try(lambda: str(t.history(period="5d").index.max())[:10])

        def analyst():
            d = t.upgrades_downgrades
            return f"{str(d.index.max())[:10]} ({len(d)} rows)"
        row["Analyst newest"] = _try(analyst)

        def earnings():
            d = t.earnings_dates.dropna(subset=["Reported EPS"])
            return str(d.index.max())[:10]
        row["Latest reported earnings"] = _try(earnings)

        def eps():
            r = t.eps_trend.loc["0q"]
            return f"now {r['current']} | 30d ago {r['30daysAgo']}"
        row["EPS estimate (0q)"] = _try(eps)

        def info():
            i = t.info
            return f"PE {i.get('trailingPE')} | fwdPE {i.get('forwardPE')} | revGrowth {i.get('revenueGrowth')}"
        row["Company info"] = _try(info)

        def options():
            e = t.options
            return f"{len(e)} expiries, first {e[0] if e else '-'}"
        row["Options"] = _try(options)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    names = [s.upper() for s in sys.argv[1:]] or ["NVDA", "JPM", "TSLA"]
    print("yfinance", yf.__version__, "| pandas", pd.__version__)
    for _, r in collect(names).iterrows():
        print("\n" + "-" * 50)
        for key, value in r.items():
            print(f"{key}: {value}")