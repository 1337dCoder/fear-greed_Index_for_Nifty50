import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime, timedelta

# Adding project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import plotly.graph_objects as go

import config
from dashboard.charts import (
    create_fgi_history_chart,
    create_signal_breakdown_chart,
    create_vix_rsi_chart,
    COLORS
)
from dashboard.gauge import create_gauge, create_mini_gauge


st.set_page_config(
    page_title="India Fear & Greed Index",
    page_icon="https://www.icmarkets.com/blog/wp-content/uploads/2017/04/pics-new7.png",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Space+Grotesk:wght@300;400;600;700&display=swap');

    /* Global dark theme */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Main title styling */
    .main-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.2rem;
        font-weight: 700;
        color: #58a6ff;
        letter-spacing: -0.02em;
        margin-bottom: 0;
    }
    .main-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #8b949e;
        margin-top: 4px;
        letter-spacing: 0.05em;
    }

    /* Metric cards */
    .metric-card {
        background: #161b22;
        border: 1px solid #21262d;
        border-radius: 10px;
        padding: 18px 22px;
        font-family: 'JetBrains Mono', monospace;
    }
    .metric-label {
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 6px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e6edf3;
    }
    .metric-delta-pos { color: #3fb950; font-size: 0.85rem; }
    .metric-delta-neg { color: #f85149; font-size: 0.85rem; }

    /* Section headers */
    .section-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        border-bottom: 1px solid #21262d;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }

    /* Signal pills */
    .signal-pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Data table */
    .dataframe {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.8rem !important;
        background: #161b22 !important;
    }

    /* Divider */
    hr {
        border-color: #21262d;
        margin: 24px 0;
    }

    /* Plotly chart background fix */
    .js-plotly-plot {
        border-radius: 10px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# DATA LOADING — Cached so it doesn't reload on every interaction
# =============================================================================
@st.cache_data(ttl=3600)  # Cache for 1 hour
def load_fgi_data() -> pd.DataFrame:
    """
    Loads the pre-computed Fear & Greed Index from CSV.
    ttl=3600 means cache expires after 1 hour (forces refresh).
    """
    path = os.path.join(config.PROCESSED_DIR, "fear_greed_index.csv")
    if not os.path.exists(path):
        return pd.DataFrame()

    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    return df


def get_label_color(label: str) -> str:
    colors = {
        "Extreme Fear":  "#f85149",
        "Fear":          "#ffa657",
        "Neutral":       "#e3b341",
        "Greed":         "#3fb950",
        "Extreme Greed": "#26a69a",
    }
    return colors.get(label, "#8b949e")


# =============================================================================
# MAIN DASHBOARD
# =============================================================================
def main():
    df = load_fgi_data()

    if df.empty:
        st.error("❌ No data found. Run `python models/composite.py` first.")
        st.code("python models/composite.py")
        return

    # Get latest valid row
    latest = df.dropna(subset=["FGI_Score"]).iloc[-1]
    prev   = df.dropna(subset=["FGI_Score"]).iloc[-2]

    score       = latest["FGI_Score"]
    label       = latest["FGI_Label"]
    score_delta = score - prev["FGI_Score"]
    label_color = get_label_color(label)

    # =========================================================================
    # HEADER
    # =========================================================================
    col_title, col_date = st.columns([3, 1])
    with col_title:
        st.markdown(
            '<div class="main-title">⚡ INDIA FEAR & GREED INDEX</div>'
            '<div class="main-subtitle">NSE · NIFTY 50 · REAL-TIME SENTIMENT ANALYSIS</div>',
            unsafe_allow_html=True
        )
    with col_date:
        st.markdown(
            f'<div style="text-align:right; padding-top:10px;">'
            f'<div class="metric-label">Last Updated</div>'
            f'<div style="font-family: JetBrains Mono; color: #58a6ff; font-size:0.9rem;">'
            f'{latest.name.strftime("%d %b %Y")}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # =========================================================================
    # ROW 1: Gauge + Key Metrics
    # =========================================================================
    col_gauge, col_metrics = st.columns([1.2, 1.8])

    with col_gauge:
        st.markdown('<div class="section-header">Current Reading</div>',
                    unsafe_allow_html=True)
        gauge_fig = create_gauge(
            score=score,
            label=label,
            date=latest.name.strftime("%d %b %Y")
        )
        st.plotly_chart(gauge_fig, use_container_width=True,
                        config={"displayModeBar": False})

    with col_metrics:
        st.markdown('<div class="section-header">Market Snapshot</div>',
                    unsafe_allow_html=True)

        r1c1, r1c2, r1c3 = st.columns(3)
        r2c1, r2c2, r2c3 = st.columns(3)

        nifty_chg = latest.get("Daily_Return", 0) * 100
        nifty_sign = "+" if nifty_chg >= 0 else ""
        nifty_color = "#3fb950" if nifty_chg >= 0 else "#f85149"

        with r1c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">NIFTY 50</div>
                <div class="metric-value">₹{latest['Nifty_Close']:,.0f}</div>
                <div style="color:{nifty_color}; font-size:0.85rem; font-family:JetBrains Mono;">
                    {nifty_sign}{nifty_chg:.2f}% today
                </div>
            </div>""", unsafe_allow_html=True)

        with r1c2:
            vix_chg = latest.get("VIX_Change", 0) * 100
            vix_sign = "+" if vix_chg >= 0 else ""
            vix_color = "#f85149" if vix_chg >= 0 else "#3fb950"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">India VIX</div>
                <div class="metric-value">{latest['VIX_Close']:.2f}</div>
                <div style="color:{vix_color}; font-size:0.85rem; font-family:JetBrains Mono;">
                    {vix_sign}{vix_chg:.1f}% change
                </div>
            </div>""", unsafe_allow_html=True)

        with r1c3:
            delta_sign = "+" if score_delta >= 0 else ""
            delta_col  = "#3fb950" if score_delta >= 0 else "#f85149"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">FGI Score</div>
                <div class="metric-value" style="color:{label_color};">{score:.1f}</div>
                <div style="color:{delta_col}; font-size:0.85rem; font-family:JetBrains Mono;">
                    {delta_sign}{score_delta:.1f} vs yesterday
                </div>
            </div>""", unsafe_allow_html=True)

        with r2c1:
            rsi_val = latest.get("RSI", 0)
            rsi_color = "#f85149" if rsi_val < 30 else ("#3fb950" if rsi_val > 70 else "#e6edf3")
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">RSI (14)</div>
                <div class="metric-value" style="color:{rsi_color};">{rsi_val:.1f}</div>
                <div style="color:#8b949e; font-size:0.8rem; font-family:JetBrains Mono;">
                    {'Oversold' if rsi_val < 30 else 'Overbought' if rsi_val > 70 else 'Neutral'}
                </div>
            </div>""", unsafe_allow_html=True)

        with r2c2:
            ret_20 = latest.get("Rolling_20d_Return", 0) * 100
            ret_sign = "+" if ret_20 >= 0 else ""
            ret_color = "#3fb950" if ret_20 >= 0 else "#f85149"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">20-Day Return</div>
                <div class="metric-value" style="color:{ret_color};">
                    {ret_sign}{ret_20:.2f}%
                </div>
                <div style="color:#8b949e; font-size:0.8rem; font-family:JetBrains Mono;">
                    Rolling momentum
                </div>
            </div>""", unsafe_allow_html=True)

        with r2c3:
            vol_ratio = latest.get("Volume_Ratio", 1.0)
            spike     = latest.get("Volume_Spike", False)
            vol_color = "#ffa657" if spike else "#e6edf3"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Volume Ratio</div>
                <div class="metric-value" style="color:{vol_color};">{vol_ratio:.2f}x</div>
                <div style="color:#8b949e; font-size:0.8rem; font-family:JetBrains Mono;">
                    {'⚡ Spike detected' if spike else 'Normal volume'}
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # =========================================================================
    # ROW 2: Signal Breakdown Mini Gauges
    # =========================================================================
    st.markdown('<div class="section-header">Signal Breakdown — What is driving the index?</div>',
                unsafe_allow_html=True)

    signals = [
        ("VIX_Score",     "India VIX"),
        ("RSI_Score",     "RSI Momentum"),
        ("Returns_Score", "Price Returns"),
        ("Volume_Score",  "Volume"),
    ]
    if "PCR_Score" in latest.index:
        signals.append(("PCR_Score", "Put-Call Ratio"))
    if "Sentiment_Score" in latest.index:
        signals.append(("Sentiment_Score", "News Sentiment"))

    gauge_cols = st.columns(len(signals))
    for col, (col_name, title) in zip(gauge_cols, signals):
        with col:
            val = latest.get(col_name, 50)
            mini_fig = create_mini_gauge(float(val), title, height=190)
            st.plotly_chart(mini_fig, use_container_width=True,
                            config={"displayModeBar": False})

    st.markdown("---")

    # =========================================================================
    # ROW 3: Historical Chart + Time Range Selector
    # =========================================================================
    st.markdown('<div class="section-header">Historical Fear & Greed Index</div>',
                unsafe_allow_html=True)

    range_col, _ = st.columns([2, 5])
    with range_col:
        time_range = st.selectbox(
            "Time Range",
            options=["1 Month", "3 Months", "6 Months", "1 Year", "2 Years", "All Time"],
            index=3,
            label_visibility="collapsed"
        )

    # Filter data based on selection
    range_map = {
        "1 Month":  30,
        "3 Months": 90,
        "6 Months": 180,
        "1 Year":   365,
        "2 Years":  730,
        "All Time": 9999
    }
    days = range_map[time_range]
    cutoff = df.index[-1] - timedelta(days=days)
    df_filtered = df[df.index >= cutoff]

    hist_fig = create_fgi_history_chart(df_filtered)
    st.plotly_chart(hist_fig, use_container_width=True,
                    config={"displayModeBar": True})

    st.markdown("---")

    # =========================================================================
    # ROW 4: VIX + RSI charts side by side
    # =========================================================================
    st.markdown('<div class="section-header">Technical Indicators</div>',
                unsafe_allow_html=True)

    vix_rsi_fig = create_vix_rsi_chart(df_filtered)
    st.plotly_chart(vix_rsi_fig, use_container_width=True,
                    config={"displayModeBar": False})

    st.markdown("---")

    # =========================================================================
    # ROW 5: Recent Data Table
    # =========================================================================
    col_table, col_dist = st.columns([2, 1])

    with col_table:
        st.markdown('<div class="section-header">Last 20 Trading Days</div>',
                    unsafe_allow_html=True)

        display_cols = {
            "Nifty_Close":   "NIFTY",
            "VIX_Close":     "VIX",
            "RSI":           "RSI",
            "FGI_Score":     "FGI Score",
            "FGI_Smooth":    "FGI (Smooth)",
            "FGI_Label":     "Sentiment",
            "Daily_Return":  "Day Return",
        }

        available = [c for c in display_cols if c in df.columns]
        table_df  = df[available].tail(20).copy()
        table_df  = table_df.rename(columns=display_cols)
        table_df.index = table_df.index.strftime("%d %b %Y")

        if "Day Return" in table_df.columns:
            table_df["Day Return"] = (table_df["Day Return"] * 100).round(2).astype(str) + "%"

        # Round numeric columns
        for col in ["NIFTY", "VIX", "RSI", "FGI Score", "FGI (Smooth)"]:
            if col in table_df.columns:
                table_df[col] = table_df[col].round(2)

        st.dataframe(
            table_df.iloc[::-1],   # Most recent first
            use_container_width=True,
            height=420
        )

    with col_dist:
        st.markdown('<div class="section-header">5-Year Distribution</div>',
                    unsafe_allow_html=True)

        dist_data = df["FGI_Label"].value_counts()
        order     = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
        bar_colors = ["#f85149", "#ffa657", "#e3b341", "#3fb950", "#26a69a"]

        dist_fig = go.Figure()
        for label_name, color in zip(order, bar_colors):
            count = dist_data.get(label_name, 0)
            pct   = 100 * count / len(df)
            dist_fig.add_trace(go.Bar(
                name=label_name,
                x=[label_name],
                y=[count],
                marker_color=color,
                text=f"{pct:.1f}%",
                textposition="outside",
                textfont=dict(color="#e6edf3", size=11),
                width=0.6
            ))

        dist_fig.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font=dict(color="#e6edf3", family="monospace"),
            height=420,
            margin=dict(l=20, r=20, t=20, b=60),
            showlegend=False,
            xaxis=dict(
                tickangle=-25,
                tickfont=dict(size=10),
                gridcolor="#21262d"
            ),
            yaxis=dict(
                gridcolor="#21262d",
                zeroline=False,
                title="Days"
            ),
            bargap=0.3
        )
        st.plotly_chart(dist_fig, use_container_width=True,
                        config={"displayModeBar": False})
    # =========================================================================
    # BACKTEST EQUITY CURVES
    # =========================================================================
    st.markdown("---")
    st.markdown('<div class="section-header">Strategy Backtest — ₹1,00,000 Initial Capital</div>',
                unsafe_allow_html=True)

    backtest_path = os.path.join(
        config.PROCESSED_DIR, "backtest_results.csv"
    )

    if os.path.exists(backtest_path):
        bt_df = pd.read_csv(
            backtest_path, index_col="Date", parse_dates=True
        )
        bt_df = bt_df * 100000   # Scale to ₹1 lakh

        bt_fig = go.Figure()

        line_styles = {
            "Buy_Hold":   dict(color="#58a6ff", width=2,   dash="solid"),
            "Contrarian": dict(color="#f85149", width=2,   dash="dash"),
            "Momentum":   dict(color="#3fb950", width=2,   dash="dot"),
        }
        labels = {
            "Buy_Hold":   "Buy & Hold",
            "Contrarian": "Contrarian (FGI<30→Buy, >70→Sell)",
            "Momentum":   "Momentum (FGI>55→Buy, <45→Sell)",
        }

        for col, style in line_styles.items():
            if col in bt_df.columns:
                bt_fig.add_trace(go.Scatter(
                    x    = bt_df.index,
                    y    = bt_df[col],
                    mode = "lines",
                    name = labels[col],
                    line = style,
                    hovertemplate = (
                        f"<b>{labels[col]}</b><br>"
                        "₹%{y:,.0f}<br>"
                        "%{x|%d %b %Y}<extra></extra>"
                    )
                ))

        bt_fig.add_hline(
            y=100000,
            line_dash="dot",
            line_color="rgba(255,255,255,0.2)",
            line_width=1
        )

        bt_fig.update_layout(
            paper_bgcolor = "#0d1117",
            plot_bgcolor  = "#0d1117",
            font          = dict(color="#e6edf3", family="monospace"),
            height        = 380,
            margin        = dict(l=60, r=20, t=20, b=40),
            legend        = dict(
                orientation = "h",
                yanchor     = "bottom",
                y           = 1.02,
                xanchor     = "right",
                x           = 1,
                bgcolor     = "rgba(0,0,0,0)",
                font        = dict(size=11)
            ),
            hovermode     = "x unified",
            yaxis         = dict(
                tickprefix  = "₹",
                tickformat  = ",.0f",
                gridcolor   = "#21262d",
                zeroline    = False
            ),
            xaxis         = dict(gridcolor="#21262d"),
        )

        st.plotly_chart(bt_fig, use_container_width=True,
                        config={"displayModeBar": True})

        # Metrics summary cards
        m1, m2, m3 = st.columns(3)
        metrics_data = [
            (m1, "Buy & Hold",   "+56.5%", "+9.7%",  "0.27",  "#58a6ff"),
            (m2, "Contrarian",   "+33.3%", "+6.1%",  "0.01",  "#f85149"),
            (m3, "Momentum",     "+79.6%", "+12.8%", "0.82",  "#3fb950"),
        ]
        for col, name, total, cagr, sharpe, color in metrics_data:
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-left:3px solid {color};">
                    <div class="metric-label">{name}</div>
                    <div style="display:flex; justify-content:space-between;
                                margin-top:8px;">
                        <div>
                            <div style="font-size:0.7rem; color:#8b949e;">
                                Total Return
                            </div>
                            <div style="font-size:1.1rem; font-weight:700;
                                        color:{color};
                                        font-family:JetBrains Mono;">
                                {total}
                            </div>
                        </div>
                        <div>
                            <div style="font-size:0.7rem; color:#8b949e;">
                                CAGR
                            </div>
                            <div style="font-size:1.1rem; font-weight:700;
                                        color:{color};
                                        font-family:JetBrains Mono;">
                                {cagr}
                            </div>
                        </div>
                        <div>
                            <div style="font-size:0.7rem; color:#8b949e;">
                                Sharpe
                            </div>
                            <div style="font-size:1.1rem; font-weight:700;
                                        color:{color};
                                        font-family:JetBrains Mono;">
                                {sharpe}
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    else:
        st.info(
            "Run `python backtesting/strategy.py` to generate backtest results."
        )
    # =========================================================================
    # ML PREDICTION PANEL
    # =========================================================================
    st.markdown("---")
    st.markdown('<div class="section-header">Machine Learning Prediction</div>',
                unsafe_allow_html=True)

    # Try to load and run prediction
    try:
        import joblib
        from models.classifier import predict_tomorrow, build_features

        model_path = os.path.join(
            config.BASE_DIR, "models", "saved", "random_forest.pkl"
        )

        if os.path.exists(model_path):

            col_lr, col_rf, col_interp = st.columns(3)

            for col, model_name, display_name in [
                (col_lr, "logistic_regression", "Logistic Regression"),
                (col_rf, "random_forest",       "Random Forest"),
            ]:
                pred = predict_tomorrow(df, model_name)

                if "error" not in pred:
                    direction = pred["prediction"]
                    conf      = pred["confidence"]
                    prob_up   = pred["prob_up"]
                    prob_down = pred["prob_down"]

                    dir_color = "#3fb950" if direction == "UP" else "#f85149"
                    dir_emoji = "📈" if direction == "UP" else "📉"

                    with col:
                        st.markdown(f"""
                        <div class="metric-card" style="text-align:center;">
                            <div class="metric-label">{display_name}</div>
                            <div style="font-size:2.5rem; margin:8px 0;">
                                {dir_emoji}
                            </div>
                            <div style="font-size:1.4rem; font-weight:700;
                                        color:{dir_color};
                                        font-family:JetBrains Mono;">
                                {direction}
                            </div>
                            <div style="color:#8b949e; font-size:0.8rem;
                                        margin-top:6px;
                                        font-family:JetBrains Mono;">
                                Confidence: {conf}%
                            </div>
                            <div style="margin-top:10px;">
                                <div style="display:flex;
                                            justify-content:space-between;
                                            font-size:0.75rem;
                                            color:#8b949e;
                                            font-family:JetBrains Mono;">
                                    <span>📉 {prob_down}%</span>
                                    <span>📈 {prob_up}%</span>
                                </div>
                                <div style="background:#21262d;
                                            border-radius:4px;
                                            height:6px; margin-top:4px;
                                            overflow:hidden;">
                                    <div style="background:{dir_color};
                                                width:{prob_up}%;
                                                height:100%;
                                                border-radius:4px;">
                                    </div>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            # Interpretation panel
            with col_interp:
                fgi_score = latest["FGI_Score"]
                fgi_label = latest["FGI_Label"]

                # Historical context
                if fgi_score < 25:
                    context = ("Extreme Fear historically precedes "
                               "reversals. Contrarian buyers watch "
                               "closely here.")
                    ctx_color = "#ffa657"
                elif fgi_score < 45:
                    context = ("Fear zone. Market may continue falling "
                               "or form a base. Watch volume for "
                               "capitulation signals.")
                    ctx_color = "#ffa657"
                elif fgi_score < 55:
                    context = ("Neutral. No strong directional bias "
                               "from sentiment. Follow price action.")
                    ctx_color = "#e3b341"
                elif fgi_score < 75:
                    context = ("Greed building. Market is trending up. "
                               "Momentum favors bulls but watch for "
                               "exhaustion.")
                    ctx_color = "#3fb950"
                else:
                    context = ("Extreme Greed. Market may be "
                               "overextended. Consider reducing risk.")
                    ctx_color = "#f85149"

                st.markdown(f"""
                <div class="metric-card" style="height:100%;">
                    <div class="metric-label">Interpretation</div>
                    <div style="font-size:0.85rem; color:#c9d1d9;
                                font-family:JetBrains Mono;
                                line-height:1.6; margin-top:8px;">
                        {context}
                    </div>
                    <div style="margin-top:12px; padding:8px;
                                background:rgba(255,255,255,0.03);
                                border-radius:6px; border-left:3px solid
                                {ctx_color};">
                        <div style="font-size:0.72rem; color:#8b949e;">
                            Current FGI
                        </div>
                        <div style="font-size:1.1rem; font-weight:700;
                                    color:{ctx_color};
                                    font-family:JetBrains Mono;">
                            {fgi_score:.1f} — {fgi_label}
                        </div>
                    </div>
                    <div style="margin-top:10px; font-size:0.68rem;
                                color:#484f58; font-family:JetBrains Mono;">
                        ⚠️ Educational only. Not financial advice.
                        CV accuracy: ~53%. Markets are uncertain.
                    </div>
                </div>
                """, unsafe_allow_html=True)

        else:
            st.info("Run `python models/classifier.py` to enable predictions.")

    except Exception as e:
        st.warning(f"ML panel unavailable: {e}")
    # =========================================================================
    # FOOTER
    # =========================================================================
    st.markdown("---")
    st.markdown(
        '<div style="text-align:center; font-family: JetBrains Mono; '
        'font-size:0.72rem; color:#484f58; padding: 10px 0;">'
        'INDIA FEAR & GREED INDEX · Built on Real NSE Data · '
        'Not Financial Advice · For Educational Purposes Only'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()