"""
UI Components - Reusable Streamlit UI elements for the defect detection app.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from typing import Dict, List


# ─── Color Constants ───────────────────────────────────────────────────────────
PASS_COLOR = "#00c896"
FAIL_COLOR = "#ef4444"
WARN_COLOR = "#f59e0b"
PRIMARY_COLOR = "#0ea5e9"
BG_CARD = "#1e2433"
TEXT_MUTED = "#8892a4"


def metric_card(label: str, value: str, delta: str = "", color: str = PRIMARY_COLOR):
    st.markdown(f"""
    <div style="
        background: {BG_CARD};
        border: 1px solid #2d3548;
        border-left: 4px solid {color};
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
    ">
        <div style="font-size:12px; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;">{label}</div>
        <div style="font-size:24px; font-weight:700; color:#f0f4ff;">{value}</div>
        {f'<div style="font-size:12px; color:{TEXT_MUTED}; margin-top:4px;">{delta}</div>' if delta else ''}
    </div>
    """, unsafe_allow_html=True)


def result_badge(result: str):
    if result == "PASS":
        color, icon, label = PASS_COLOR, "✓", "NO DEFECT DETECTED — PASS"
    elif result == "FAIL":
        color, icon, label = FAIL_COLOR, "✕", "DEFECT DETECTED — FAIL"
    else:
        color, icon, label = WARN_COLOR, "⚠", "UNCERTAIN — MANUAL REVIEW REQUIRED"

    st.markdown(f"""
    <div style="
        background: {color}1a;
        border: 2px solid {color};
        border-radius: 14px;
        padding: 24px;
        text-align: center;
        margin: 16px 0;
    ">
        <div style="font-size:48px; color:{color}; line-height:1;">{icon}</div>
        <div style="font-size:22px; font-weight:800; color:{color}; margin-top:8px; letter-spacing:1px;">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def quality_gauge(score: int):
    if score >= 80:
        color = PASS_COLOR
    elif score >= 50:
        color = WARN_COLOR
    else:
        color = FAIL_COLOR

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Quality Score", "font": {"size": 16, "color": "#8892a4"}},
        number={"font": {"size": 40, "color": color}, "suffix": "/100"},
        gauge={
            "axis": {"range": [0, 100], "tickfont": {"color": "#8892a4"}, "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": "#1a1f2e",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 40],  "color": "rgba(239, 68, 68, 0.2)"},
                {"range": [40, 70], "color": "rgba(245, 158, 11, 0.2)"},
                {"range": [70, 100],"color": "rgba(0, 200, 150, 0.2)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": score
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f0f4ff"},
        height=220,
        margin=dict(t=40, b=10, l=20, r=20)
    )
    st.plotly_chart(fig, use_container_width=True)


def confidence_bars(top3: List):
    labels = [f"{cls.capitalize()}" for cls, _ in top3]
    values = [conf * 100 for _, conf in top3]
    colors = []
    for cls, conf in top3:
        if cls == "normal":
            colors.append(PASS_COLOR)
        elif conf * 100 == max(values):
            colors.append(FAIL_COLOR)
        else:
            colors.append(PRIMARY_COLOR)

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in values],
        textposition="inside",
        textfont={"color": "white", "size": 13, "family": "monospace"},
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>"
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f0f4ff"},
        height=180,
        margin=dict(t=10, b=10, l=0, r=10),
        xaxis=dict(range=[0, 100], showgrid=True, gridcolor="#2d3548",
                   tickfont={"color": TEXT_MUTED}),
        yaxis=dict(showgrid=False, tickfont={"color": "#f0f4ff", "size": 14}),
        bargap=0.35
    )
    st.plotly_chart(fig, use_container_width=True)


def prediction_pie(all_probs: Dict):
    labels = [k.capitalize() for k in all_probs.keys()]
    values = [v * 100 for v in all_probs.values()]
    pie_colors = [PASS_COLOR, WARN_COLOR, "#f97316", FAIL_COLOR, "#dc2626"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker_colors=pie_colors,
        textinfo="label+percent",
        textfont={"size": 12, "color": "white"},
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>"
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f0f4ff"},
        showlegend=False,
        height=260,
        margin=dict(t=10, b=10, l=10, r=10),
        annotations=[dict(
            text="<b>Distribution</b>",
            x=0.5, y=0.5,
            font_size=12,
            font_color=TEXT_MUTED,
            showarrow=False
        )]
    )
    st.plotly_chart(fig, use_container_width=True)


def history_table(records: List[Dict]):
    if not records:
        st.info("No inspection history found.")
        return

    import pandas as pd

    df = pd.DataFrame(records)

    # Select only the columns we need using original lowercase names
    df = df[["timestamp", "image_name", "prediction", "confidence", "quality_score", "result"]]

    # Format timestamp BEFORE renaming columns
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        pass

    # Format confidence BEFORE renaming
    df["confidence"] = df["confidence"].apply(lambda x: f"{x:.1f}%")

    # Capitalize prediction BEFORE renaming
    df["prediction"] = df["prediction"].str.capitalize()

    # NOW rename columns for display
    df.columns = ["Timestamp", "Image", "Prediction", "Confidence (%)", "Quality Score", "Result"]

    def color_result(val):
        if val == "PASS":
            return "color: #00c896; font-weight: bold"
        elif val == "FAIL":
            return "color: #ef4444; font-weight: bold"
        return "color: #f59e0b; font-weight: bold"

    styled = df.style.map(color_result, subset=["Result"])
    st.dataframe(styled, use_container_width=True, hide_index=True)


def defect_info_card(defect_info: Dict, prediction: str):
    if not defect_info:
        return
    color = defect_info.get("color", PRIMARY_COLOR)
    severity = defect_info.get("severity", "N/A")
    cause = defect_info.get("cause", "N/A")
    action = defect_info.get("action", "N/A")

    st.markdown(f"""
    <div style="
        background: {BG_CARD};
        border: 1px solid {color}66;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    ">
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:14px;">
            <div style="width:12px; height:12px; border-radius:50%; background:{color};"></div>
            <span style="font-size:16px; font-weight:700; color:#f0f4ff; text-transform:uppercase; letter-spacing:1px;">
                {prediction}
            </span>
            <span style="
                background:{color}22; color:{color}; 
                border:1px solid {color}44; border-radius:20px; 
                padding:2px 12px; font-size:11px; font-weight:600;
            ">Severity: {severity}</span>
        </div>
        <div style="margin-bottom:10px;">
            <span style="font-size:11px; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:1px;">Probable Cause</span>
            <p style="color:#c8d0e0; margin:4px 0 0 0; font-size:14px;">{cause}</p>
        </div>
        <div>
            <span style="font-size:11px; color:{TEXT_MUTED}; text-transform:uppercase; letter-spacing:1px;">Recommended Action</span>
            <p style="color:#c8d0e0; margin:4px 0 0 0; font-size:14px;">{action}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


def section_header(title: str, icon: str = ""):
    st.markdown(f"""
    <div style="
        display:flex; align-items:center; gap:10px;
        padding-bottom:10px;
        border-bottom: 1px solid #2d3548;
        margin: 24px 0 16px 0;
    ">
        <span style="font-size:20px;">{icon}</span>
        <span style="font-size:18px; font-weight:700; color:#f0f4ff; letter-spacing:0.5px;">{title}</span>
    </div>
    """, unsafe_allow_html=True)