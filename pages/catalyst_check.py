import pandas as pd
import streamlit as st
import yfinance as yf

from yf_session import get_ticker

# ============================================================
# TEMPORARY CHECK PAGE: "what does Yahoo really send us for analyst actions?"
# It changes nothing in your scores. Delete this file when we are done.
# ============================================================
st.set_page_config(page_title="Catalyst check", page_icon="🔎", layout="wide")
st.title("🔎 Catalyst Action check")
st.caption(f"yfinance version: {yf.__version__}  |  pandas version: {pd.__version__}")

text = st.text_input("Tickers to check (separate with commas)", "AAPL, MSFT, NVDA, JPM, XOM, TSLA")


def look_at(symbol):
    """Downloads fresh data (no memory) and describes it in plain words."""
    result = {"Ticker": symbol}
    try:
        data = get_ticker(symbol).upgrades_downgrades
    except Exception as e:
        result["What came back"] = f"ERROR: {type(e).__name__}: {str(e)[:150]}"
        return result, None

    if data is None:
        result["What came back"] = "None (nothing)"
        return result, None
    if data.empty:
        result["What came back"] = "Empty table"
        return result, data

    newest = data.index.max()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=14)
    index = data.index
    if getattr(index, "tz", None) is None:
        index = index.tz_localize("UTC")

    recent = data[index >= cutoff]
    result["What came back"] = "A table"
    result["Rows in total"] = len(data)
    result["Newest date"] = str(newest)[:19]
    result["Rows in last 14 days"] = len(recent)
    result["Columns"] = ", ".join(map(str, data.columns))
    if "Action" in data.columns:
        result["Action values (last 14 days)"] = ", ".join(sorted(map(str, recent["Action"].unique()))) or "-"
        result["Action values (all)"] = ", ".join(sorted(map(str, data["Action"].unique())))
    return result, data


if st.button("Run the check", type="primary"):
    symbols = [s.strip().upper() for s in text.split(",") if s.strip()][:10]
    summaries, tables = [], {}
    for symbol in symbols:
        summary, data = look_at(symbol)
        summaries.append(summary)
        tables[symbol] = data

    st.subheader("Summary")
    st.dataframe(pd.DataFrame(summaries), use_container_width=True)

    st.subheader("Newest 8 rows for each ticker")
    for symbol, data in tables.items():
        if data is not None and not data.empty:
            st.markdown(f"**{symbol}**")
            st.dataframe(data.sort_index(ascending=False).head(8), use_container_width=True)

    st.info("Take a screenshot of this whole page and send it to Claude.")