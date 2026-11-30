import math

import pandas as pd
import streamlit as st

from sector_map import TICKER_TRUE_SECTOR
from fundamentals import (SECTOR_EV_EBITDA_NEUTRAL, _get_company_info,
                          _get_earnings_dates, _get_eps_trend)

# ============================================================
# "DOWNLOAD RAW DATA" BUTTON
#
# Makes a spreadsheet (CSV file) with one row per stock, showing the
# actual figures behind the scores (revenue growth, margins and so on).
#
# It does NOT change any score.
#
# It reuses data the scan has just downloaded. Anything that failed
# during the scan is left blank, so this button never retries it.
# The file is built once per scan and then remembered.
# ============================================================


def _number(value):
    """Returns a normal number, or None if the value is missing or not a number."""
    try:
        number = float(str(value).replace("%", ""))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _percent(value):
    """Turns a fraction into a percentage (0.15 becomes 15.0)."""
    number = _number(value)
    return None if number is None else round(number * 100, 2)


def _download_failed(result):
    return result.get("issue") == "failed" and result.get("score") is None


def _safe_fetch(fetch_function, ticker):
    try:
        return fetch_function(ticker)
    except Exception:
        return None


def _company_figures(ticker, info):
    trailing_pe = _number(info.get("trailingPE"))
    forward_pe = _number(info.get("forwardPE"))
    ev_ebitda = _number(info.get("enterpriseToEbitda"))
    sector_median = SECTOR_EV_EBITDA_NEUTRAL.get(TICKER_TRUE_SECTOR.get(ticker))

    pe_gap = None
    if trailing_pe is not None and forward_pe is not None and trailing_pe > 0 and forward_pe > 0:
        pe_gap = round((trailing_pe - forward_pe) / trailing_pe * 100, 2)

    # Same limits as the scoring: ignore negative or extreme EV/EBITDA
    ev_gap = None
    if sector_median is not None and ev_ebitda is not None and 0 < ev_ebitda <= 100:
        ev_gap = round((sector_median - ev_ebitda) / sector_median * 100, 2)

    return {
        "Trailing P/E": trailing_pe,
        "Forward P/E": forward_pe,
        "P/E gap %": pe_gap,
        "Price to Sales": _number(info.get("priceToSalesTrailing12Months")),
        "EV/EBITDA": ev_ebitda,
        "EV/EBITDA sector median": sector_median,
        "EV/EBITDA cheaper than sector %": ev_gap,
        "Revenue growth %": _percent(info.get("revenueGrowth")),
        "Earnings growth %": _percent(info.get("earningsGrowth")),
        "Net margin %": _percent(info.get("profitMargins")),
        "ROE %": _percent(info.get("returnOnEquity")),
        "Debt/Equity": _number(info.get("debtToEquity")),
        "Current ratio": _number(info.get("currentRatio")),
    }


def _earnings_surprise_percent(earnings_dates):
    try:
        reported = earnings_dates.dropna(subset=["Reported EPS"]).sort_index(ascending=False)
        latest = reported.iloc[0]
        surprise = _number(latest.get("Surprise(%)"))
        if surprise is None:
            estimate = _number(latest.get("EPS Estimate"))
            actual = _number(latest.get("Reported EPS"))
            if estimate is None or actual is None or estimate == 0:
                return None
            surprise = (actual - estimate) / abs(estimate) * 100
        return round(surprise, 2)
    except Exception:
        return None


def _eps_revision_percent(eps_trend):
    try:
        row = eps_trend.loc["0q"]
        current = _number(row.get("current"))
        past = _number(row.get("30daysAgo"))
        if current is None or past is None or past == 0:
            return None
        return round((current - past) / abs(past) * 100, 2)
    except Exception:
        return None


def _build_row(name, ticker, columns):
    row = {"Stock": name, "Ticker": ticker, "Sector": TICKER_TRUE_SECTOR.get(ticker)}

    # --- Scores, exactly as shown in the table ---
    scaled = {column: result.get("scaled") for column, result in columns.items()}
    present = [value for value in scaled.values() if value is not None]
    row["Master Score"] = round(sum(present), 1) + 0.0 if present else None
    for column, value in scaled.items():
        row[f"Score: {column}"] = value

    # --- Technical, options and analyst figures (already stored by the scan) ---
    technical = columns["Technicals"]["details"]
    row["Price vs SMA 50 %"] = _number(technical.get("Price vs SMA 50"))
    row["Price vs SMA 200 %"] = _number(technical.get("Price vs SMA 200"))
    row["SMA 50 vs SMA 200 %"] = _number(technical.get("SMA 50 vs SMA 200"))
    row["Trend score before sector"] = _number(technical.get("Trend Score (before sector)"))

    row["Put/Call ratio"] = _number(columns["Options"]["details"].get("Put/Call Ratio (blended)"))

    catalyst = columns["Catalyst Action"]
    if catalyst["score"] is None:
        row["Upgrades (14 days)"] = None
        row["Downgrades (14 days)"] = None
    else:
        summary = str(catalyst["details"].get("Catalyst Action", ""))
        row["Upgrades (14 days)"] = summary.count("Upgrade: ")
        row["Downgrades (14 days)"] = summary.count("Downgrade: ")

    # --- Company figures ---
    info = None
    if not _download_failed(columns["Growth"]):
        info = _safe_fetch(_get_company_info, ticker)
    row.update(_company_figures(ticker, info or {}))

    earnings_dates = None
    if not _download_failed(columns["Earnings Surprise"]):
        earnings_dates = _safe_fetch(_get_earnings_dates, ticker)
    row["Earnings surprise %"] = _earnings_surprise_percent(earnings_dates)

    eps_trend = None
    if not _download_failed(columns["EPS Revision"]):
        eps_trend = _safe_fetch(_get_eps_trend, ticker)
    row["EPS revision 30d %"] = _eps_revision_percent(eps_trend)

    row["Data issues"] = ", ".join(
        f"{column} ({result['issue']})" for column, result in columns.items() if result.get("issue"))

    return row


def show_raw_data_download(breakdown_data, universe_name):
    """Shows the download button underneath the results table."""
    if not breakdown_data:
        return

    try:
        # Build the file only when there is a new scan
        if st.session_state.get("raw_data_source") is not breakdown_data:
            with st.spinner("Preparing raw data..."):
                rows = [_build_row(name, item["Ticker"], item["Columns"])
                        for name, item in breakdown_data.items()]
            table = pd.DataFrame(rows)
            table.insert(0, "Universe", universe_name)
            table.insert(1, "File created (UTC)", pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M"))

            # "utf-8-sig" makes symbols and emojis open correctly in Excel
            st.session_state.raw_data_csv = table.to_csv(index=False).encode("utf-8-sig")
            st.session_state.raw_data_source = breakdown_data

        safe_name = "".join(c if c.isascii() and c.isalnum() else " " for c in universe_name)
        safe_name = "_".join(safe_name.split())
        today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")

        st.download_button(
            "⬇️ Download raw data",
            data=st.session_state.raw_data_csv,
            file_name=f"raw_data_{safe_name}_{today}.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.warning(f"The raw data file could not be prepared: {e}")
