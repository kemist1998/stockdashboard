from datetime import datetime
import math
import requests

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock & Index Monitor", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="stVerticalBlockBorderWrapper"] {
        padding: 6px 8px;
        margin-bottom: 12px;
        border-radius: 12px;
    }
    h2, h3 {
        margin-top: 10px !important;
        margin-bottom: 12px !important;
    }
    hr {
        margin-top: 18px !important;
        margin-bottom: 18px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Fixed Market Overview Tickers (8 Items) ---
MARKET_OVERVIEW = {
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "Russell 2000": "^RUT",
    "10Y Bond Yield": "^TNX",
    "VIX": "^VIX",
    "Gold": "GC=F",
    "Bitcoin": "BTC-USD",
    "Crude Oil": "CL=F",
}

# --- Set-in-Stone Followed Stocks (^IXIC excluded since it's in Market Overview) ---
FIXED_FOLLOWED_STOCKS = [
    ("DUOL", "DUOL"),
    ("NVDA", "NVDA"),
    ("Nasdaq 100 Dec 26", "NQ=F"),
    ("BE", "BE"),
    ("VZ", "VZ"),
    ("STRL", "STRL"),
    ("Bitcoin USD", "BTC-USD"),
    ("SNOW", "SNOW"),
    ("SPCX", "SPCX"),
    ("SK hynix", "SKHY"),
    ("Nordea", "NDA-FI.HE"),
    ("Handelsbanken", "SHB-A.ST"),
]

# Timeframe presets matching the bottom-bar style (including 3Y, 5Y, MAX)
TIMEFRAME_CONFIGS = [
    ("1D", "1d", "1m"),
    ("5D", "5d", "15m"),
    ("1M", "1mo", "1d"),
    ("6M", "6mo", "1d"),
    ("1Y", "1y", "1d"),
    ("3Y", "3y", "1wk"),
    ("5Y", "5y", "1wk"),
    ("MAX", "max", "1mo"),
]
TIMEFRAME_MAP = {label: (p, i) for label, p, i in TIMEFRAME_CONFIGS}


def classify_fear_greed(score: float) -> tuple[str, str]:
    if score < 25:
        return "Extreme Fear", "#dc2626"
    if score < 45:
        return "Fear", "#ea580c"
    if score <= 55:
        return "Neutral", "#6b7280"
    if score <= 75:
        return "Greed", "#16a34a"
    return "Extreme Greed", "#15803d"


@st.cache_data(ttl=900, show_spinner=False)
def fetch_cnn_fear_and_greed() -> dict:
    """Fetch CNN Fear & Greed current score, rating, and recent history."""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.cnn.com/markets/fear-and-greed",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=8)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return {"available": False}

    fg = payload.get("fear_and_greed") or {}
    score = fg.get("score")
    if score is None:
        return {"available": False}

    score_val = float(score)
    prev_close = fg.get("previous_close")
    delta = score_val - float(prev_close) if prev_close is not None else None
    rating = (
        str(fg.get("rating") or classify_fear_greed(score_val)[0])
        .replace("_", " ")
        .title()
    )
    _, color = classify_fear_greed(score_val)

    hist_points = []
    hist_raw = (payload.get("fear_and_greed_historical") or {}).get("data") or []
    for pt in hist_raw[-30:]:
        if isinstance(pt, dict) and pt.get("y") is not None:
            hist_points.append(float(pt["y"]))

    return {
        "available": True,
        "score": score_val,
        "rating": rating,
        "delta": delta,
        "color": color,
        "history": hist_points,
    }


def render_cnn_fear_greed_top():
    """Render CNN Fear & Greed sentiment bar/card at the top of the dashboard."""
    fg = fetch_cnn_fear_and_greed()
    with st.container(border=True):
        if not fg.get("available"):
            st.markdown("**CNN Fear & Greed Index** — `Unavailable`")
            st.caption("Could not reach CNN Fear & Greed data feed.")
            return

        score = fg["score"]
        rating = fg["rating"]
        delta = fg["delta"]
        color = fg["color"]
        pct_pos = max(0.0, min(100.0, score))

        delta_html = ""
        if delta is not None:
            d_color = "#16a34a" if delta >= 0 else "#dc2626"
            delta_html = (
                f"<span style='font-size:0.92rem; font-weight:700; color:{d_color}; "
                f"margin-left:10px; font-variant-numeric:tabular-nums;'>"
                f"{delta:+.1f} vs prev close</span>"
            )

        left_col, right_col = st.columns(
            [2.2, 1.8], gap="large", vertical_alignment="center"
        )
        with left_col:
            st.markdown(
                f"<div style='font-size:0.88rem; font-weight:700; opacity:0.8; margin-bottom:4px;'>"
                f"CNN Fear & Greed Index (0–100)</div>"
                f"<div style='display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; margin:4px 0 10px 0;'>"
                f"<span style='font-size:1.85rem; font-weight:800; color:{color}; "
                f"font-variant-numeric:tabular-nums; line-height:1.1;'>{score:.1f}</span>"
                f"<span style='font-size:0.98rem; font-weight:700; color:{color};'>{rating}</span>"
                f"{delta_html}"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='position:relative; height:10px; border-radius:999px; "
                f"background:linear-gradient(90deg, #dc2626 0%, #ea580c 25%, "
                f"#9ca3af 50%, #65a30d 75%, #15803d 100%); margin-top:8px;'>"
                f"<div style='position:absolute; top:-3px; left:calc({pct_pos:.1f}% - 8px); "
                f"width:16px; height:16px; border-radius:50%; background:#ffffff; "
                f"border:2.5px solid #111827; box-shadow:0 1px 3px rgba(0,0,0,0.35);'></div>"
                f"</div>"
                f"<div style='display:flex; justify-content:space-between; font-size:0.74rem; "
                f"opacity:0.7; margin-top:6px;'>"
                f"<span>0 Extreme Fear</span><span>25 Fear</span><span>50 Neutral</span>"
                f"<span>75 Greed</span><span>100 Extreme Greed</span></div>",
                unsafe_allow_html=True,
            )

        with right_col:
            hist = fg.get("history") or []
            if len(hist) >= 2:
                spark = go.Figure(
                    go.Scatter(
                        y=hist,
                        mode="lines",
                        line=dict(color=color, width=2.1),
                        hovertemplate="Score: %{y:.1f}<extra></extra>",
                    )
                )
                spark.update_layout(
                    height=86,
                    margin=dict(l=8, r=46, t=8, b=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    xaxis=dict(visible=False),
                    yaxis=dict(
                        side="right",
                        range=[-4, 104],
                        tickvals=[0, 50, 100],
                        tickfont=dict(size=9.5, color="#6b7280"),
                        showgrid=True,
                        gridcolor="rgba(128,128,128,0.14)",
                        zeroline=False,
                    ),
                )
                st.plotly_chart(
                    spark,
                    config={"displayModeBar": False},
                    key="cnn_fg_spark",
                    width="stretch",
                )


# --- Data Fetching & Search ---
@st.cache_data(ttl=60, show_spinner=False)
def _fetch_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = yf.Ticker(symbol).history(period=period, interval=interval)
        if df is None or df.empty:
            return pd.DataFrame()
        return df.dropna(subset=["Close"])
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_long_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    return _fetch_history(symbol, period, interval)


def load_data(symbol: str, period: str, interval: str = "1d") -> pd.DataFrame:
    if period in {"3y", "5y", "max"}:
        return _fetch_long_history(symbol, period, interval)
    return _fetch_history(symbol, period, interval)


@st.cache_data(ttl=300, show_spinner=False)
def search_yahoo_tickers(query: str, max_results: int = 8) -> list[dict]:
    """Search Yahoo Finance symbols/companies via yfinance.Search."""
    q = query.strip()
    if len(q) < 2:
        return []
    try:
        results = yf.Search(q, max_results=max_results).quotes or []
    except Exception:
        return []

    matches = []
    for item in results:
        if not isinstance(item, dict):
            continue
        symbol = (item.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        name = (
            item.get("shortname")
            or item.get("longname")
            or item.get("name")
            or symbol
        )
        exchange = item.get("exchDisp") or item.get("exchange") or ""
        qtype = item.get("quoteType") or ""
        meta = " · ".join(p for p in (qtype, exchange) if p)
        label = f"{symbol} — {name}"
        if meta:
            label = f"{label} ({meta})"
        matches.append({"symbol": symbol, "label": label})
    return matches


def _nice_step(span: float, target_intervals: int = 2) -> float:
    """Pick a clean step size like 10, 25, 50, 100, 250, 500, 5000, etc."""
    if span <= 0:
        return 1.0
    raw_step = span / target_intervals
    magnitude = 10 ** math.floor(math.log10(raw_step))
    normalized = raw_step / magnitude
    if normalized <= 1.0:
