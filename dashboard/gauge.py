import plotly.graph_objects as go
import pandas as pd


def create_gauge(score: float, label: str, date: str) -> go.Figure:
    """
    for creating a semicircular Fear & Greed gauge.
    Parameters:
        score : Current FGI score (0-100)
        label : Current label e.g. "Fear"
        date  : Date string for the reading
    """

    # Color based on zone
    if score < 25:
        needle_color = "#ef5350"
        emoji = "😨"
    elif score < 45:
        needle_color = "#ffa726"
        emoji = "😟"
    elif score < 55:
        needle_color = "#ffee58"
        emoji = "😐"
    elif score < 75:
        needle_color = "#66bb6a"
        emoji = "😊"
    else:
        needle_color = "#26a69a"
        emoji = "🤑"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        number=dict(
            font=dict(size=52, color=needle_color, family="monospace"),
            suffix=""
        ),
        title=dict(
            text=f"{emoji} {label}<br><span style='font-size:13px;color:#8b949e'>{date}</span>",
            font=dict(size=22, color="#e6edf3")
        ),
        delta=dict(
            reference=50,           # Delta vs neutral
            increasing=dict(color="#66bb6a"),
            decreasing=dict(color="#ef5350"),
            valueformat=".1f",
            suffix=" vs neutral"
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickvals=[0, 25, 45, 55, 75, 100],
                ticktext=["0", "25", "45", "55", "75", "100"],
                tickfont=dict(size=10, color="#8b949e"),
                tickwidth=1,
                tickcolor="#8b949e"
            ),
            bar=dict(
                color=needle_color,
                thickness=0.25
            ),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[
                dict(range=[0,  25], color="rgba(211,47,47,0.25)"),
                dict(range=[25, 45], color="rgba(245,124,0,0.20)"),
                dict(range=[45, 55], color="rgba(251,192,45,0.15)"),
                dict(range=[55, 75], color="rgba(56,142,60,0.20)"),
                dict(range=[75, 100],color="rgba(27,94,32,0.25)"),
            ],
            threshold=dict(
                line=dict(color=needle_color, width=3),
                thickness=0.85,
                value=score
            )
        )
    ))

    # Zone labels on the gauge
    label_positions = [
        (12,  "EXTREME\nFEAR",  "#ef5350"),
        (35,  "FEAR",           "#ffa726"),
        (50,  "NEUTRAL",        "#ffee58"),
        (65,  "GREED",          "#66bb6a"),
        (87,  "EXTREME\nGREED", "#26a69a"),
    ]

    fig.update_layout(
        paper_bgcolor="#0d1117",
        font=dict(color="#e6edf3"),
        height=350,
        margin=dict(l=30, r=30, t=20, b=10),
    )

    return fig


def create_mini_gauge(score: float, title: str, height: int = 200) -> go.Figure:
    """
    Creates a smaller gauge for individual signal scores.
    Used in the signal breakdown panel.
    """

    if score < 25:     color = "#ef5350"
    elif score < 45:   color = "#ffa726"
    elif score < 55:   color = "#ffee58"
    elif score < 75:   color = "#66bb6a"
    else:              color = "#26a69a"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title=dict(
            text=title,
            font=dict(size=13, color="#8b949e")
        ),
        number=dict(
            font=dict(size=28, color=color),
        ),
        gauge=dict(
            axis=dict(
                range=[0, 100],
                tickvals=[0, 50, 100],
                tickfont=dict(size=9, color="#8b949e")
            ),
            bar=dict(color=color, thickness=0.3),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[
                dict(range=[0,  25], color="rgba(211,47,47,0.2)"),
                dict(range=[25, 45], color="rgba(245,124,0,0.15)"),
                dict(range=[45, 55], color="rgba(251,192,45,0.1)"),
                dict(range=[55, 75], color="rgba(56,142,60,0.15)"),
                dict(range=[75, 100],color="rgba(27,94,32,0.2)"),
            ],
        )
    ))

    fig.update_layout(
        paper_bgcolor="#161b22",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
    )

    return fig