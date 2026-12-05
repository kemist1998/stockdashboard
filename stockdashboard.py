from datetime import datetime, timezone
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


def format_large_number(val: float | int | None, prefix: str = "$") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    num = float(val)
    sign = "-" if num < 0 else ""
    num = abs(num)
    if num >= 1e12:
        return f"{sign}{prefix}{num / 1e12:.2f}T"
    if num >= 1e9:
        return f"{sign}{prefix}{num / 1e9:.2f}B"
    if num >= 1e6:
        return f"{sign}{prefix}{num / 1e6:.2f}M"
    if num >= 1e3:
        return f"{sign}{prefix}{num / 1e3:.2f}K"
    return f"{sign}{prefix}{num:,.2f}"


def format_news_date(raw_date) -> str:
    if not raw_date:
        return ""
    if isinstance(raw_date, (int, float)):
        try:
            dt = datetime.fromtimestamp(raw_date, tz=timezone.utc)
            return dt.strftime("%b %d, %Y %H:%M UTC")
        except Exception:
            return ""
    if isinstance(raw_date, str):
        try:
            cleaned = raw_date.replace("Z", "+00:00")
            dt = datetime.fromisoformat(cleaned)
            return dt.strftime("%b %d, %Y %H:%M")
        except Exception:
            return raw_date[:16]
    return ""


def _build_fundamentals_and_news_payload(symbol: str) -> tuple[dict, list[dict], bool]:
    """Calculate key financial metrics from cloud-reliable yfinance endpoints & fetch news."""
    t = yf.Ticker(symbol)

    # 1. Market Cap, 52W Range, Currency, Last Price, and Shares Outstanding via fast_info
    market_cap = None
    low_52 = None
    high_52 = None
    currency = "USD"
    last_price = None
    shares_out = None

    try:
        fast = t.fast_info
        market_cap = getattr(fast, "market_cap", None)
        low_52 = getattr(fast, "year_low", None)
        high_52 = getattr(fast, "year_high", None)
        currency = getattr(fast, "currency", None) or "USD"
        last_price = getattr(fast, "last_price", None)
        shares_out = getattr(fast, "shares", None)
    except Exception:
        pass

    if shares_out is None and market_cap and last_price and float(last_price) > 0:
        shares_out = float(market_cap) / float(last_price)

    curr_prefix = "$" if currency == "USD" else f"{currency} "

    # 2. Revenue (TTM), YoY Revenue Growth, Net Income (TTM), Profit Margin, EPS (TTM)
    total_rev = None
    rev_growth = None
    net_inc_ttm = None
    profit_margin = None
    trailing_eps = None

    try:
        inc = t.quarterly_income_stmt
        if inc is not None and not inc.empty:
            recent_q = inc.iloc[:, :4]

            if "Total Revenue" in recent_q.index:
                rev_vals = recent_q.loc["Total Revenue"].dropna()
                if not rev_vals.empty:
                    total_rev = float(rev_vals.sum())

            if "Total Revenue" in inc.index and inc.shape[1] >= 5:
                q_latest = inc.loc["Total Revenue"].iloc[0]
                q_yoy = inc.loc["Total Revenue"].iloc[4]
                if pd.notna(q_latest) and pd.notna(q_yoy) and float(q_yoy) != 0:
                    rev_growth = (float(q_latest) - float(q_yoy)) / abs(float(q_yoy))

            for ni_label in ("Net Income", "Net Income Common Stockholders"):
                if ni_label in recent_q.index:
                    ni_vals = recent_q.loc[ni_label].dropna()
                    if not ni_vals.empty:
                        net_inc_ttm = float(ni_vals.sum())
                        break

            if total_rev and total_rev != 0 and net_inc_ttm is not None:
                profit_margin = net_inc_ttm / total_rev

            for eps_label in ("Diluted EPS", "Basic EPS"):
                if eps_label in recent_q.index:
                    eps_vals = recent_q.loc[eps_label].dropna()
                    if len(eps_vals) >= 4:
                        trailing_eps = float(eps_vals.sum())
                        break
    except Exception:
        pass

    # Derive EPS (TTM) from Net Income / Shares Outstanding if quarterly EPS rows aren't populated
    if trailing_eps is None and net_inc_ttm is not None and shares_out and float(shares_out) > 0:
        trailing_eps = net_inc_ttm / float(shares_out)

    # 3. Free Cash Flow (TTM) from quarterly_cashflow
    fcf = None
    try:
        cf = t.quarterly_cashflow
        if cf is not None and not cf.empty:
            recent_cf = cf.iloc[:, :4]
            if "Free Cash Flow" in recent_cf.index:
                fcf_vals = recent_cf.loc["Free Cash Flow"].dropna()
                if not fcf_vals.empty:
                    fcf = float(fcf_vals.sum())
            elif (
                "Operating Cash Flow" in recent_cf.index
                and "Capital Expenditure" in recent_cf.index
            ):
                ocf = recent_cf.loc["Operating Cash Flow"].dropna()
                capex = recent_cf.loc["Capital Expenditure"].dropna()
                if not ocf.empty and not capex.empty:
                    # CapEx is typically reported as a negative number in yfinance
                    fcf = float(ocf.sum()) + float(capex.sum())
    except Exception:
        pass

    # 4. Trailing P/E = Market Cap / Net Income (TTM) (fallback: Last Price / EPS)
    trailing_pe = None
    if market_cap and net_inc_ttm and net_inc_ttm > 0:
        trailing_pe = float(market_cap) / float(net_inc_ttm)
    elif last_price and trailing_eps and trailing_eps > 0:
        trailing_pe = float(last_price) / float(trailing_eps)

    # 5. Trailing 12M Dividend Yield from t.dividends
    div_str = "N/A"
    try:
        divs = t.dividends
        if divs is not None and not divs.empty and last_price and float(last_price) > 0:
            cutoff = divs.index.max() - pd.Timedelta(days=365)
            ttm_div = float(divs[divs.index > cutoff].sum())
            if ttm_div > 0:
                div_str = f"{(ttm_div / float(last_price)) * 100.0:.2f}%"
    except Exception:
        pass

    # 6. 5-Year Monthly Beta vs S&P 500 (^GSPC)
    beta_val = None
    if not symbol.startswith("^"):
        try:
            s_hist = load_data(symbol, "5y", "1mo")["Close"].pct_change().dropna()
            m_hist = load_data("^GSPC", "5y", "1mo")["Close"].pct_change().dropna()
            # Normalize timezone index so inner join aligns cleanly
            s_hist.index = s_hist.index.tz_localize(None)
            m_hist.index = m_hist.index.tz_localize(None)
            joined = pd.concat([s_hist, m_hist], axis=1, join="inner").dropna()
            if len(joined) >= 24:
                cov = joined.iloc[:, 0].cov(joined.iloc[:, 1])
                var = joined.iloc[:, 1].var()
                if var and var > 0:
                    beta_val = float(cov / var)
        except Exception:
            pass

    margin_str = f"{profit_margin * 100.0:.2f}%" if profit_margin is not None else "N/A"
    rev_growth_str = f"{rev_growth * 100.0:+.2f}%" if rev_growth is not None else "N/A"
    range_52_str = (
        f"{curr_prefix}{low_52:,.2f} – {curr_prefix}{high_52:,.2f}"
        if (low_52 is not None and high_52 is not None)
        else "N/A"
    )

    metrics = [
        ("Market Cap", format_large_number(market_cap, prefix=curr_prefix)),
        ("Trailing P/E", f"{trailing_pe:.2f}x" if trailing_pe is not None else "N/A"),
        ("EPS (TTM)", f"{curr_prefix}{trailing_eps:,.2f}" if trailing_eps is not None else "N/A"),
        ("Revenue (TTM)", format_large_number(total_rev, prefix=curr_prefix)),
        ("Revenue Growth (YoY)", rev_growth_str),
        ("Profit Margin", margin_str),
        ("Free Cash Flow (TTM)", format_large_number(fcf, prefix=curr_prefix)),
        ("52-Week Range", range_52_str),
        ("Dividend Yield (TTM)", div_str),
        ("Beta (5Y)", f"{beta_val:.2f}" if beta_val is not None else "N/A"),
    ]

    # 7. News headlines
    try:
        raw_news = t.news or []
    except Exception:
        raw_news = []

    headlines = []
    for item in raw_news[:8]:
        if not isinstance(item, dict):
            continue
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = (content.get("title") or "").strip()
        if not title:
            continue

        provider = content.get("provider")
        publisher = (
            provider.get("displayName", "")
            if isinstance(provider, dict)
            else (content.get("publisher") or "")
        )

        canonical = content.get("canonicalUrl")
        click_through = content.get("clickThroughUrl")
        if isinstance(canonical, dict) and canonical.get("url"):
            link = canonical["url"]
        elif isinstance(click_through, dict) and click_through.get("url"):
            link = click_through["url"]
        else:
            link = content.get("link") or ""

        raw_date = content.get("pubDate") or content.get("providerPublishTime")
        headlines.append(
            {
                "title": title,
                "publisher": publisher,
                "link": link,
                "pub_date": format_news_date(raw_date),
            }
        )

    fundamentals = {"metrics": metrics}
    has_any_metric = any(val != "N/A" for _, val in metrics)
    return fundamentals, headlines, has_any_metric


@st.cache_data(ttl=600, show_spinner=False)
def _cached_fundamentals_and_news(symbol: str) -> tuple[dict, list[dict]]:
    fundamentals, headlines, has_any_metric = _build_fundamentals_and_news_payload(symbol)
    if not has_any_metric and not headlines:
        raise RuntimeError(f"Empty fundamental payload for {symbol}")
    return fundamentals, headlines


def fetch_ticker_fundamentals_and_news(symbol: str) -> tuple[dict, list[dict]]:
    """Retrieve calculated fundamentals & news without caching transient rate-limit failures."""
    cache_store = st.session_state.setdefault("fundamentals_fallback_cache", {})
    try:
        fundamentals, headlines = _cached_fundamentals_and_news(symbol)
        cache_store[symbol] = (fundamentals, headlines)
        return fundamentals, headlines
    except Exception:
        if symbol in cache_store:
            return cache_store[symbol]
        fundamentals, headlines, _ = _build_fundamentals_and_news_payload(symbol)
        return fundamentals, headlines


def render_viewer_fundamentals_and_news(symbol: str):
    """Render calculated key financial metrics and latest headlines below the Stock Viewer."""
    fundamentals, headlines = fetch_ticker_fundamentals_and_news(symbol)

    st.markdown("#### Key Financial Metrics & Recent Headlines")

    metrics_list = fundamentals.get("metrics") or []
    with st.container(border=True):
        cols_per_row = 5
        for row_start in range(0, len(metrics_list), cols_per_row):
            row_items = metrics_list[row_start : row_start + cols_per_row]
            cols = st.columns(cols_per_row, gap="medium")
            for idx, (m_label, m_value) in enumerate(row_items):
                with cols[idx]:
                    st.markdown(
                        f"<div style='padding:4px 2px;'>"
                        f"<div style='font-size:0.78rem; opacity:0.7; font-weight:600;'>"
                        f"{m_label}</div>"
                        f"<div style='font-size:1.12rem; font-weight:700; "
                        f"font-variant-numeric:tabular-nums; margin-top:2px;'>"
                        f"{m_value}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    with st.container(border=True):
        st.markdown(f"**Latest Headlines for {symbol}**")
        if not headlines:
            st.caption("No recent headlines returned for this symbol.")
            return

        for article in headlines:
            meta_line = " · ".join(
                p for p in (article["publisher"], article["pub_date"]) if p
            )
            if article["link"]:
                st.markdown(f"- **[{article['title']}]({article['link']})**")
            else:
                st.markdown(f"- **{article['title']}**")
            if meta_line:
                st.caption(f"  {meta_line}")


def _nice_step(span: float, target_intervals: int = 2) -> float:
    """Pick a clean step size like 10, 25, 50, 100, 250, 500, 5000, etc."""
    if span <= 0:
        return 1.0
    raw_step = span / target_intervals
    magnitude = 10 ** math.floor(math.log10(raw_step))
    normalized = raw_step / magnitude
    if normalized <= 1.0:
        nice_norm = 1.0
    elif normalized <= 2.0:
        nice_norm = 2.0
    elif normalized <= 2.5:
        nice_norm = 2.5
    elif normalized <= 5.0:
        nice_norm = 5.0
    else:
        nice_norm = 10.0
    return nice_norm * magnitude


def format_tick_label(val: float, step: float, is_yield: bool = False) -> str:
    if is_yield:
        return f"{val:.2f}%"
    if step >= 1.0:
        return f"{val:,.0f}"
    if step >= 0.1:
        return f"{val:,.1f}"
    return f"{val:,.2f}"


def format_val(val: float, is_yield: bool = False, prefix: str = "") -> str:
    if is_yield:
        return f"{val:.2f}%"
    return f"{prefix}{val:,.2f}"


def calc_period_pct(df: pd.DataFrame) -> float | None:
    if df.empty or len(df) < 2:
        return None
    first_val = float(df["Close"].iloc[0])
    last_val = float(df["Close"].iloc[-1])
    if first_val == 0:
        return None
    return ((last_val / first_val) - 1) * 100.0


def build_mini_window_data(
    label: str,
    symbol: str,
    df: pd.DataFrame,
    is_yield: bool = False,
    currency_prefix: str = "",
    zero_baseline: bool = False,
) -> dict:
    if df.empty:
        return {"label": label, "symbol": symbol, "empty": True}

    closes = [float(x) for x in df["Close"].tolist()]
    latest = closes[-1]
    prev = closes[-2] if len(closes) > 1 else latest
    delta = latest - prev
    pct = (delta / prev) * 100.0 if prev != 0 else 0.0

    data_low = min(0.0, min(closes)) if zero_baseline else min(closes)
    data_high = max(closes)
    raw_span = data_high - data_low

    step = _nice_step(
        raw_span if raw_span > 0 else (abs(data_high) * 0.05 or 1.0),
        target_intervals=2,
    )
    tick_low = math.floor(data_low / step) * step
    tick_high = math.ceil(data_high / step) * step
    if tick_high == tick_low:
        tick_high = tick_low + step
    tick_mid = (tick_low + tick_high) / 2.0

    pad = step * 0.15
    y_min = min(tick_low - pad, data_low - pad * 0.5)
    y_max = max(tick_high + pad, data_high + pad * 0.5)

    tick_vals = [tick_low, tick_mid, tick_high]
    tick_texts = [
        format_tick_label(v, step=step, is_yield=is_yield) for v in tick_vals
    ]

    return {
        "label": label,
        "symbol": symbol,
        "empty": False,
        "is_yield": is_yield,
        "latest": latest,
        "current_str": format_val(latest, is_yield=is_yield, prefix=currency_prefix),
        "delta_str": f"{delta:+.2f} ({pct:+.2f}%)",
        "is_positive": delta >= 0,
        "y_min": y_min,
        "y_max": y_max,
        "tick_vals": tick_vals,
        "tick_texts": tick_texts,
        "closes": closes,
    }


def make_mini_sparkline(card: dict) -> go.Figure:
    """Compact line sparkline with evenly spaced, clean right-axis range ticks."""
    line_color = "#16a34a" if card["is_positive"] else "#dc2626"
    hover_fmt = (
        "%{y:.2f}%<extra></extra>" if card["is_yield"] else "%{y:,.2f}<extra></extra>"
    )

    fig = go.Figure(
        go.Scatter(
            y=card["closes"],
            mode="lines",
            line=dict(color=line_color, width=2.0),
            hovertemplate=hover_fmt,
        )
    )
    fig.update_layout(
        height=108,
        margin=dict(l=6, r=68, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(
            side="right",
            range=[card["y_min"], card["y_max"]],
            tickmode="array",
            tickvals=card["tick_vals"],
            ticktext=card["tick_texts"],
            tickfont=dict(size=9.5, color="#6b7280"),
            showgrid=True,
            gridcolor="rgba(128,128,128,0.14)",
            zeroline=False,
        ),
    )
    return fig


def render_mini_window_grid(
    cards: list[dict],
    cols_per_row: int = 4,
    grid_id: str = "grid",
):
    """Render mini cards with title + current value + delta above, and scaled line chart."""
    for row_start in range(0, len(cards), cols_per_row):
        row_cards = cards[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for idx, card in enumerate(row_cards):
            with cols[idx]:
                with st.container(border=True):
                    if card["empty"]:
                        st.markdown(f"**{card['label']}** (`{card['symbol']}`)")
                        st.caption("No data available")
                        continue

                    sub_label = (
                        f" <span style='font-size:0.75rem; opacity:0.65;'>({card['symbol']})</span>"
                        if card["label"] != card["symbol"]
                        else ""
                    )
                    chg_color = "#16a34a" if card["is_positive"] else "#dc2626"
                    st.markdown(
                        f"<div style='font-size:0.86rem; font-weight:600; opacity:0.88; "
                        f"margin-bottom:2px;'>{card['label']}{sub_label}</div>"
                        f"<div style='display:flex; align-items:baseline; gap:8px; "
                        f"margin:2px 0 8px 0; flex-wrap:wrap;'>"
                        f"<span style='font-size:1.38rem; font-weight:800; "
                        f"font-variant-numeric:tabular-nums; line-height:1.15;'>"
                        f"{card['current_str']}</span>"
                        f"<span style='font-size:0.82rem; font-weight:700; color:{chg_color}; "
                        f"font-variant-numeric:tabular-nums;'>{card['delta_str']}</span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(
                        make_mini_sparkline(card),
                        config={"displayModeBar": False},
                        key=f"spark_{grid_id}_{card['symbol']}_{row_start}_{idx}",
                        width="stretch",
                    )


def format_x_axis(df: pd.DataFrame, interval: str) -> list:
    if interval.endswith("m") or interval.endswith("h"):
        return df.index.strftime("%b %d %H:%M")
    return df.index.strftime("%Y-%m-%d")


def make_yahoo_style_chart(
    df: pd.DataFrame,
    interval: str,
    chart_style: str,
    show_ma: bool,
    y_axis_type: str,
    is_yield: bool = False,
) -> go.Figure:
    """Detailed chart with right Y-axis, current price badge, and volume bars."""
    x_vals = format_x_axis(df, interval)
    closes = df["Close"].astype(float)
    latest_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) > 1 else latest_close
    is_up = latest_close >= prev_close
    badge_color = "#16a34a" if is_up else "#dc2626"

    has_volume = "Volume" in df.columns and df["Volume"].notna().any()

    if has_volume:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[0.84, 0.16],
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    if chart_style == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=x_vals,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=closes,
                name="Price",
                increasing_line_color="#16a34a",
                decreasing_line_color="#dc2626",
            ),
            row=1,
            col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=closes,
                mode="lines",
                name="Close",
                line=dict(color="#2563eb", width=1.8),
                hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_ma and len(closes) >= 2:
        ma20 = closes.rolling(window=20).mean()
        ma50 = closes.rolling(window=50).mean()
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=ma20,
                mode="lines",
                name="20 MA",
                line=dict(width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=ma50,
                mode="lines",
                name="50 MA",
                line=dict(width=1.2, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.add_hline(
        y=latest_close,
        line_dash="dot",
        line_color=badge_color,
        line_width=1.2,
        row=1,
        col=1,
    )

    badge_text = (
        f"<b>{latest_close:.2f}%</b>" if is_yield else f"<b>{latest_close:,.2f}</b>"
    )
    fig.add_annotation(
        x=1.0,
        xref="paper",
        y=latest_close,
        yref="y",
        text=badge_text,
        showarrow=False,
        xanchor="left",
        xshift=4,
        font=dict(color="white", size=11),
        bgcolor=badge_color,
        borderpad=3,
    )

    if has_volume:
        vol_colors = [
            "rgba(22, 163, 74, 0.35)"
            if float(df["Close"].iloc[i]) >= float(df["Open"].iloc[i])
            else "rgba(220, 38, 38, 0.35)"
            for i in range(len(df))
        ]
        fig.add_trace(
            go.Bar(
                x=x_vals,
                y=df["Volume"].fillna(0),
                name="Volume",
                marker_color=vol_colors,
                hovertemplate="Vol: %{y:,.0f}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(
            side="right",
            showticklabels=False,
            showgrid=False,
            row=2,
            col=1,
        )

    fig.update_yaxes(
        side="right",
        type="log" if y_axis_type == "Log" else "linear",
        tickformat=".2f%" if is_yield else ",.2f",
        showgrid=True,
        gridcolor="rgba(128, 128, 128, 0.15)",
        row=1,
        col=1,
    )
    fig.update_xaxes(
        showgrid=False,
        rangeslider_visible=False,
        nticks=8,
    )

    fig.update_layout(
        height=460,
        margin=dict(l=10, r=78, t=12, b=10),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=11),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --- Page Header ---
st.title("Stock & Index Monitoring Dashboard")

if "selected_tf" not in st.session_state:
    st.session_state["selected_tf"] = "1M"

if "viewer_ticker" not in st.session_state:
    st.session_state["viewer_ticker"] = "NVDA"

if "searched_tickers" not in st.session_state:
    st.session_state["searched_tickers"] = []

# --- Sidebar Controls (Stock Viewer Search & Chart Settings Only) ---
st.sidebar.header("Stock Viewer")

search_query = st.sidebar.text_input(
    "Search Ticker or Company (e.g., goo)",
    placeholder="Type at least 2 characters...",
)

matches = search_yahoo_tickers(search_query)
if matches:
    label_to_symbol = {m["label"]: m["symbol"] for m in matches}
    picked_label = st.sidebar.selectbox(
        "Matching Results",
        options=list(label_to_symbol.keys()),
        key="ticker_search_matches",
    )
    picked_symbol = label_to_symbol[picked_label]

    if st.sidebar.button("Open in Stock Viewer", key="open_searched_ticker_btn"):
        if picked_symbol not in st.session_state["searched_tickers"]:
            st.session_state["searched_tickers"].insert(0, picked_symbol)
        st.session_state["viewer_ticker"] = picked_symbol
        st.session_state["stock_viewer_select"] = picked_symbol
        st.sidebar.success(f"Viewing {picked_symbol}")
elif len(search_query.strip()) >= 2:
    st.sidebar.caption("No matching symbols found.")

st.sidebar.divider()
st.sidebar.header("Chart Settings")

mini_window_mode = st.sidebar.radio(
    "Followed Stocks Mini-Window Range",
    options=["1M Sparkline", "Match Viewer Timeframe"],
    index=0,
)

sparkline_scale_mode = st.sidebar.radio(
    "Mini-Window Scale",
    options=["Auto (Min-Max)", "Zero Baseline"],
    index=0,
)
use_zero_baseline = sparkline_scale_mode == "Zero Baseline"

chart_style = st.sidebar.radio(
    "Viewer Chart Style",
    options=["Line", "Candlestick"],
    index=0,
)

y_axis_type = st.sidebar.radio(
    "Viewer Chart Y-Axis Scale",
    options=["Linear", "Log"],
    index=0,
)

show_ma = st.sidebar.checkbox("Show 20 & 50 Period Moving Averages", value=False)
auto_refresh = st.sidebar.toggle("Auto-refresh every 1 minute", value=True)


# --- Auto-Refreshing Dashboard ---
@st.fragment(run_every="1m" if auto_refresh else None)
def render_dashboard():
    active_tf = st.session_state["selected_tf"]
    period, interval = TIMEFRAME_MAP[active_tf]

    st.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")

    # Top Sentiment Bar: CNN Fear & Greed Index
    render_cnn_fear_greed_top()

    # 1. Market Overview (1-Month Trend)
    st.subheader("Market Overview (1-Month Trend)")
    index_cards = [
        build_mini_window_data(
            label=name,
            symbol=symbol,
            df=load_data(symbol, period="1mo", interval="1d"),
            is_yield=(symbol == "^TNX"),
            zero_baseline=use_zero_baseline,
        )
        for name, symbol in MARKET_OVERVIEW.items()
    ]
    render_mini_window_grid(index_cards, cols_per_row=4, grid_id="overview")

    st.divider()

    # 2. Set-in-Stone Followed Stocks (Independent of Search / Viewer)
    mini_period, mini_interval = (
        ("1mo", "1d") if mini_window_mode == "1M Sparkline" else (period, interval)
    )
    st.subheader(f"Followed Stocks ({len(FIXED_FOLLOWED_STOCKS)}) — {mini_window_mode}")

    followed_cards = [
        build_mini_window_data(
            label=label,
            symbol=symbol,
            df=load_data(symbol, period=mini_period, interval=mini_interval),
            is_yield=(symbol == "^TNX"),
            zero_baseline=use_zero_baseline,
        )
        for label, symbol in FIXED_FOLLOWED_STOCKS
    ]
    render_mini_window_grid(followed_cards, cols_per_row=4, grid_id="followed")

    st.divider()

    # 3. Stock Viewer (Receives Searched Tickers + Any Followed Symbol)
    st.subheader("Stock Viewer")

    followed_symbols = [sym for _, sym in FIXED_FOLLOWED_STOCKS]
    viewer_options = list(
        dict.fromkeys(
            [st.session_state["viewer_ticker"]]
            + st.session_state["searched_tickers"]
            + followed_symbols
        )
    )

    if (
        "stock_viewer_select" not in st.session_state
        or st.session_state["stock_viewer_select"] not in viewer_options
    ):
        st.session_state["stock_viewer_select"] = st.session_state["viewer_ticker"]

    selected_viewer = st.selectbox(
        "Stock Viewer Ticker",
        options=viewer_options,
        key="stock_viewer_select",
    )
    st.session_state["viewer_ticker"] = selected_viewer

    focus_df = load_data(selected_viewer, period, interval)
    if focus_df.empty:
        st.error(f"Could not fetch data for {selected_viewer} ({active_tf}).")
        return

    is_focus_yield = selected_viewer == "^TNX"
    closes = [float(x) for x in focus_df["Close"].tolist()]
    latest = closes[-1]
    prev = closes[-2] if len(closes) > 1 else latest
    delta = latest - prev
    pct = (delta / prev) * 100.0 if prev != 0 else 0.0
    delta_color = "#16a34a" if delta >= 0 else "#dc2626"

    st.markdown(
        f"<div style='font-size:1.35rem; font-weight:700; margin-bottom:2px;'>"
        f"{selected_viewer}</div>"
        f"<div style='display:flex; align-items:baseline; gap:10px; flex-wrap:wrap;'>"
        f"<span style='font-size:2.1rem; font-weight:800; "
        f"font-variant-numeric:tabular-nums; line-height:1.1;'>"
        f"{format_val(latest, is_yield=is_focus_yield)}</span>"
        f"<span style='font-size:1.25rem; font-weight:700; color:{delta_color}; "
        f"font-variant-numeric:tabular-nums;'>{delta:+.2f} ({pct:+.2f}%)</span>"
        f"</div>"
        f"<div style='font-size:0.8rem; opacity:0.7; margin-top:2px; margin-bottom:8px;'>"
        f"Timeframe: {active_tf} ({interval})</div>",
        unsafe_allow_html=True,
    )

    fig = make_yahoo_style_chart(
        df=focus_df,
        interval=interval,
        chart_style=chart_style,
        show_ma=show_ma,
        y_axis_type=y_axis_type,
        is_yield=is_focus_yield,
    )
    st.plotly_chart(
        fig,
        config={"displayModeBar": False},
        key=f"viewer_chart_{selected_viewer}_{active_tf}_{chart_style}_{y_axis_type}_{show_ma}",
        width="stretch",
    )

    tf_cols = st.columns(len(TIMEFRAME_CONFIGS), gap="small")
    for idx, (tf_label, tf_period, tf_interval) in enumerate(TIMEFRAME_CONFIGS):
        tf_df = load_data(selected_viewer, tf_period, tf_interval)
        tf_pct = calc_period_pct(tf_df)
        is_active = tf_label == active_tf

        with tf_cols[idx]:
            btn_label = f"[{tf_label}]" if is_active else tf_label
            if st.button(
                btn_label,
                key=f"tf_btn_{selected_viewer}_{tf_label}",
                width="stretch",
                type="primary" if is_active else "secondary",
            ):
                st.session_state["selected_tf"] = tf_label
                st.rerun(scope="fragment")

            if tf_pct is not None:
                pct_color = "#16a34a" if tf_pct >= 0 else "#dc2626"
                st.markdown(
                    f"<div style='text-align:center; font-size:0.78rem; font-weight:700; "
                    f"color:{pct_color}; font-variant-numeric:tabular-nums; margin-top:2px;'>"
                    f"{tf_pct:+.2f}%</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='text-align:center; font-size:0.78rem; opacity:0.5;'>—</div>",
                    unsafe_allow_html=True,
                )

    with st.expander(f"View Recent Data for {selected_viewer}"):
        st.dataframe(
            focus_df.tail(20).sort_index(ascending=False),
            width="stretch",
        )
        csv = focus_df.to_csv().encode("utf-8")
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"{selected_viewer}_{period}_{interval}.csv",
            mime="text/csv",
            key=f"download_{selected_viewer}_{period}_{interval}",
        )

    # 4. Calculated Key Financial Metrics & Latest Headlines Below Stock Viewer
    render_viewer_fundamentals_and_news(selected_viewer)


render_dashboard()
