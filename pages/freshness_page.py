import streamlit as st

from freshness_check import collect

st.set_page_config(page_title="Freshness check", page_icon="🕒", layout="wide")
st.title("🕒 Data freshness check")
st.caption("Temporary page. It changes nothing. Delete it when we are done.")

text = st.text_input("Tickers (separate with commas)", "NVDA, JPM, TSLA")
if st.button("Run the check", type="primary"):
    symbols = [s.strip().upper() for s in text.split(",") if s.strip()][:6]
    table = collect(symbols)
    for _, row in table.iterrows():
        st.markdown(f"**{row['Ticker']}**")
        for key, value in row.items():
            if key != "Ticker":
                st.text(f"{key}: {value}")
            