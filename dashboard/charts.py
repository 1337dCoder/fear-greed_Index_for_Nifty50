import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


# Color palette — consistent across all charts
COLORS = {
    "extreme_fear":  "#d32f2f",   # Deep red
    "fear":          "#f57c00",   # Orange
    "neutral":       "#fbc02d",   # Yellow
    "greed":         "#388e3c",   # Green
    "extreme_greed": "#1b5e20",   # Deep green
    "nifty":         "#3787e3",   # Blue for NIFTY line
    "vix":           "#6a1b9a",   # Purple for VIX
    "background":    "#0c0e12",   # Dark background
    "card":          "#161b22",   # Slightly lighter card bg
    "text":          "#e6edf3",   # Light text
    "grid":          "#21262d",   # Subtle grid lines
}


def score_to_color(score: float) -> str:
    """Maps a 0-100 FGI score to the appropriate color."""
    if score < 25:   return COLORS["extreme_fear"]
    elif score < 45: return COLORS["fear"]
    elif score < 55: return COLORS["neutral"]
    elif score < 75: return COLORS["greed"]
    else:            return COLORS["extreme_greed"]


def create_fgi_history_chart(df: pd.DataFrame) -> go.Figure:

    df = df.dropna(subset=["FGI_Score"])

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.65, 0.35],
        subplot_titles=("Fear & Greed Index (0-100)", "NIFTY 50 Price")
    )

    # --- Zone background bands ---
    zones = [
        (0,  25, "rgba(211,47,47,0.08)",   "Extreme Fear"),
        (25, 45, "rgba(245,124,0,0.08)",   "Fear"),
        (45, 55, "rgba(251,192,45,0.08)",  "Neutral"),
        (55, 75, "rgba(56,142,60,0.08)",   "Greed"),
        (75, 100,"rgba(27,94,32,0.08)",    "Extreme Greed"),
    ]
    for y0, y1, color, name in zones:
        fig.add_hrect(
            y0=y0, y1=y1,
            fillcolor=color,
            line_width=0,
            row=1, col=1,
            annotation_text=name,
            annotation_position="left",
            annotation=dict(
                font_size=9,
                font_color="rgba(230,237,243,0.4)"
            )
        )

    # --- FGI Score line (colored segments) ---
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["FGI_Score"],
            mode="lines",
            name="FGI Score",
            line=dict(width=2, color="#58a6ff"),
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.07)",
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "FGI Score: <b>%{y:.1f}</b><br>"
                "<extra></extra>"
            )
        ),
        row=1, col=1
    )

    # --- Smoothed FGI line ---
    if "FGI_Smooth" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["FGI_Smooth"],
                mode="lines",
                name="FGI (5-day smooth)",
                line=dict(width=2.5, color="#f0883e", dash="dash"),
                hovertemplate=(
                    "FGI Smooth: <b>%{y:.1f}</b><extra></extra>"
                )
            ),
            row=1, col=1
        )

    # --- Reference lines ---
    for y_val, color, label in [(25, "#d32f2f", "Fear"), (75, "#388e3c", "Greed")]:
        fig.add_hline(
            y=y_val, line_dash="dot",
            line_color=color, line_width=1,
            opacity=0.5, row=1, col=1
        )

    # --- NIFTY Price ---
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Nifty_Close"],
            mode="lines",
            name="NIFTY 50",
            line=dict(width=1.8, color=COLORS["nifty"]),
            hovertemplate=(
                "NIFTY: <b>₹%{y:,.0f}</b><extra></extra>"
            )
        ),
        row=2, col=1
    )

    # --- Layout ---
    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"], family="monospace"),
        height=580,
        margin=dict(l=60, r=20, t=50, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="right", x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11)
        ),
        hovermode="x unified",
    )

    fig.update_xaxes(
        gridcolor=COLORS["grid"],
        showgrid=True,
        zeroline=False
    )
    fig.update_yaxes(
        gridcolor=COLORS["grid"],
        showgrid=True,
        zeroline=False,
        row=1, col=1,
        range=[0, 100]
    )
    fig.update_yaxes(
        gridcolor=COLORS["grid"],
        showgrid=True,
        zeroline=False,
        row=2, col=1
    )

    return fig


def create_signal_breakdown_chart(latest_row: pd.Series) -> go.Figure:
    signals = {
        "VIX":     latest_row.get("VIX_Score",     50),
        "RSI":     latest_row.get("RSI_Score",     50),
        "Returns": latest_row.get("Returns_Score", 50),
        "Volume":  latest_row.get("Volume_Score",  50),
    }

    # Add optional signals if present
    if "PCR_Score" in latest_row.index:
        signals["PCR"] = latest_row["PCR_Score"]
    if "Sentiment_Score" in latest_row.index:
        signals["Sentiment"] = latest_row["Sentiment_Score"]

    names  = list(signals.keys())
    scores = list(signals.values())
    colors = [score_to_color(s) for s in scores]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=names,
        x=scores,
        orientation="h",
        marker=dict(
            color=colors,
            line=dict(color="rgba(255,255,255,0.1)", width=1)
        ),
        text=[f"{s:.1f}" for s in scores],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="<b>%{y}</b>: %{x:.1f}/100<extra></extra>",
        width=0.5
    ))

    # Neutral reference line at 50
    fig.add_vline(
        x=50, line_dash="dash",
        line_color="rgba(255,255,255,0.3)",
        line_width=1.5
    )

    fig.add_annotation(
        x=25, y=len(names) - 0.5,
        text="← FEAR",
        showarrow=False,
        font=dict(color=COLORS["extreme_fear"], size=10)
    )
    fig.add_annotation(
        x=75, y=len(names) - 0.5,
        text="GREED →",
        showarrow=False,
        font=dict(color=COLORS["extreme_greed"], size=10)
    )

    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"]),
        height=280,
        margin=dict(l=80, r=60, t=20, b=20),
        xaxis=dict(
            range=[0, 110],
            gridcolor=COLORS["grid"],
            showgrid=True,
            zeroline=False
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
        showlegend=False
    )

    return fig


def create_vix_rsi_chart(df: pd.DataFrame) -> go.Figure:
    df = df.dropna(subset=["VIX_Close", "RSI"])

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("India VIX — Fear Gauge", "RSI(14) — Momentum"),
        horizontal_spacing=0.08
    )

    # VIX
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["VIX_Close"],
            mode="lines",
            name="India VIX",
            line=dict(color=COLORS["vix"], width=1.5),
            fill="tozeroy",
            fillcolor="rgba(106,27,154,0.1)",
        ),
        row=1, col=1
    )
    fig.add_hline(y=20, line_dash="dash", line_color="#f57c00",
                  line_width=1, opacity=0.6, row=1, col=1)
    fig.add_hline(y=12, line_dash="dash", line_color="#388e3c",
                  line_width=1, opacity=0.6, row=1, col=1)

    # RSI
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df["RSI"],
            mode="lines",
            name="RSI(14)",
            line=dict(color="#58a6ff", width=1.5),
        ),
        row=1, col=2
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#d32f2f",
                  line_width=1, opacity=0.6, row=1, col=2)
    fig.add_hline(y=30, line_dash="dash", line_color="#388e3c",
                  line_width=1, opacity=0.6, row=1, col=2)
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(211,47,47,0.05)",
                  line_width=0, row=1, col=2)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(56,142,60,0.05)",
                  line_width=0, row=1, col=2)

    fig.update_layout(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"]),
        height=300,
        margin=dict(l=50, r=20, t=40, b=30),
        showlegend=False,
        hovermode="x unified"
    )
    fig.update_xaxes(gridcolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zeroline=False)
    fig.update_yaxes(range=[0, 100], row=1, col=2)

    return fig