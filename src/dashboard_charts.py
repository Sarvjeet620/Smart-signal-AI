"""Reusable Plotly figure builders for the Smart Signal AI Streamlit dashboard."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import (
    PHASE_EW_GREEN,
    PHASE_EW_YELLOW,
    PHASE_LABELS,
    PHASE_NS_GREEN,
    PHASE_NS_YELLOW,
)
from src.simulation.base import SimulationSnapshot


def _axis_colors(phase: int) -> tuple[str, str]:
    """Return (ns_color, ew_color) hex codes for current signal phase."""
    if phase == PHASE_NS_GREEN:
        return "#22c55e", "#ef4444"
    if phase == PHASE_NS_YELLOW:
        return "#f59e0b", "#ef4444"
    if phase == PHASE_EW_GREEN:
        return "#ef4444", "#22c55e"
    if phase == PHASE_EW_YELLOW:
        return "#ef4444", "#f59e0b"
    return "#ef4444", "#ef4444"


def _map_vehicle_xy(veh: Dict[str, Any]) -> tuple[float, float]:
    """Map lane + pos_ratio (0..1 from entry to stop line) onto [-100, 100] canvas."""
    app = str(veh["approach"])
    lane = str(veh["lane"])
    ratio = float(veh["pos_ratio"])
    lane_idx = 0 if lane.endswith("_0") else 1
    # Right-hand traffic offsets around road center (road spans [-16, 16])
    offset = 10.5 if lane_idx == 0 else 4.5
    dist_from_center = 18.0 + (1.0 - ratio) * 78.0

    if app == "N":
        return -offset, dist_from_center
    if app == "S":
        return offset, -dist_from_center
    if app == "E":
        return dist_from_center, offset
    # W
    return -dist_from_center, -offset


def build_intersection_figure(snapshot: SimulationSnapshot | None) -> go.Figure:
    """Render live 4-way intersection schematic with signal lights and vehicles."""
    fig = go.Figure()

    # Road surfaces
    fig.add_shape(type="rect", x0=-100, y0=-16, x1=100, y1=16, fillcolor="#1e293b", line=dict(width=0))
    fig.add_shape(type="rect", x0=-16, y0=-100, x1=16, y1=100, fillcolor="#1e293b", line=dict(width=0))
    fig.add_shape(type="rect", x0=-16, y0=-16, x1=16, y1=16, fillcolor="#334155", line=dict(color="#475569", width=1))

    # Center yellow dividers
    for x0, y0, x1, y1 in [
        (0, 18, 0, 98),
        (0, -98, 0, -18),
        (18, 0, 98, 0),
        (-98, 0, -18, 0),
    ]:
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#eab308", width=2, dash="dash"))

    # Stop lines
    for x0, y0, x1, y1 in [
        (-15, 17, -1, 17),
        (1, -17, 15, -17),
        (17, 1, 17, 15),
        (-17, -15, -17, -1),
    ]:
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#f8fafc", width=3))

    phase = snapshot.phase if snapshot else PHASE_NS_GREEN
    ns_color, ew_color = _axis_colors(phase)

    # Traffic signal beacons
    signals_x = [-18, 18, 18, -18]
    signals_y = [18, -18, 18, -18]
    signals_c = [ns_color, ns_color, ew_color, ew_color]
    fig.add_trace(
        go.Scatter(
            x=signals_x,
            y=signals_y,
            mode="markers",
            marker=dict(size=16, color=signals_c, line=dict(color="#ffffff", width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if snapshot is not None:
        moving_x, moving_y, moving_txt = [], [], []
        stopped_x, stopped_y, stopped_txt = [], [], []

        for veh in snapshot.vehicle_positions:
            vx, vy = _map_vehicle_xy(veh)
            txt = f"{veh['id']} ({veh['lane']}) | {float(veh['speed']):.1f} m/s"
            if veh["stopped"]:
                stopped_x.append(vx)
                stopped_y.append(vy)
                stopped_txt.append(txt)
            else:
                moving_x.append(vx)
                moving_y.append(vy)
                moving_txt.append(txt)

        if moving_x:
            fig.add_trace(
                go.Scatter(
                    x=moving_x,
                    y=moving_y,
                    mode="markers",
                    name="Moving Vehicles",
                    text=moving_txt,
                    hoverinfo="text",
                    marker=dict(size=10, color="#38bdf8", symbol="square", line=dict(color="#0f172a", width=1)),
                )
            )
        if stopped_x:
            fig.add_trace(
                go.Scatter(
                    x=stopped_x,
                    y=stopped_y,
                    mode="markers",
                    name="Queued / Stopped",
                    text=stopped_txt,
                    hoverinfo="text",
                    marker=dict(size=10, color="#f97316", symbol="square", line=dict(color="#ffffff", width=1)),
                )
            )

        app = snapshot.approach_stats
        annotations = [
            dict(x=-55, y=82, text=f"<b>NORTH</b><br>Q: {app['N'].queue} | Veh: {app['N'].vehicles}", showarrow=False, font=dict(color="#e2e8f0", size=12), bgcolor="#0f172a"),
            dict(x=55, y=-82, text=f"<b>SOUTH</b><br>Q: {app['S'].queue} | Veh: {app['S'].vehicles}", showarrow=False, font=dict(color="#e2e8f0", size=12), bgcolor="#0f172a"),
            dict(x=72, y=42, text=f"<b>EAST</b><br>Q: {app['E'].queue} | Veh: {app['E'].vehicles}", showarrow=False, font=dict(color="#e2e8f0", size=12), bgcolor="#0f172a"),
            dict(x=-72, y=-42, text=f"<b>WEST</b><br>Q: {app['W'].queue} | Veh: {app['W'].vehicles}", showarrow=False, font=dict(color="#e2e8f0", size=12), bgcolor="#0f172a"),
        ]
    else:
        annotations = []

    fig.update_layout(
        title=dict(
            text=f"Live Intersection J0 — {PHASE_LABELS.get(phase, 'Ready')}",
            font=dict(size=15),
        ),
        xaxis=dict(range=[-102, 102], showgrid=False, zeroline=False, showticklabels=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(range=[-102, 102], showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#0f172a",
        paper_bgcolor="rgba(0,0,0,0)",
        height=440,
        margin=dict(l=10, r=10, t=42, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
        annotations=annotations,
    )
    return fig


def build_queue_timeseries(df: pd.DataFrame) -> go.Figure:
    """Plot N-S vs E-W queue lengths and AI predicted green duration over time."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=df["step"], y=df["ns_queue"], name="N-S Queue", line=dict(color="#38bdf8", width=2.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df["step"], y=df["ew_queue"], name="E-W Queue", line=dict(color="#fb923c", width=2.5)),
        secondary_y=False,
    )
    if "predicted_green_sec" in df.columns and df["predicted_green_sec"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["step"],
                y=df["predicted_green_sec"],
                name="Target Green (s)",
                line=dict(color="#22c55e", width=1.8, dash="dot"),
            ),
            secondary_y=True,
        )

    fig.update_layout(
        title="Real-Time Axis Queues & Adaptive Green Target",
        height=340,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.08),
    )
    fig.update_xaxes(title_text="Simulation Step (s)")
    fig.update_yaxes(title_text="Queued Vehicles", secondary_y=False)
    fig.update_yaxes(title_text="Green Duration (s)", secondary_y=True)
    return fig


def build_wait_speed_timeseries(df: pd.DataFrame) -> go.Figure:
    """Plot average wait time per vehicle and mean intersection speed."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=df["step"], y=df["avg_wait_per_veh"], name="Avg Wait / Veh (s)", line=dict(color="#f43f5e", width=2.5)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=df["step"], y=df["avg_speed_mps"], name="Mean Speed (m/s)", line=dict(color="#10b981", width=2)),
        secondary_y=True,
    )
    fig.update_layout(
        title="Delay vs. Mean Flow Speed",
        height=340,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.08),
    )
    fig.update_xaxes(title_text="Simulation Step (s)")
    fig.update_yaxes(title_text="Avg Wait (s)", secondary_y=False)
    fig.update_yaxes(title_text="Speed (m/s)", secondary_y=True)
    return fig


def build_approach_bar_chart(snapshot: SimulationSnapshot) -> go.Figure:
    """Bar chart comparing vehicles and queued vehicles across N, S, E, W."""
    rows = []
    for app in ("N", "S", "E", "W"):
        st_app = snapshot.approach_stats[app]
        rows.append({"Approach": app, "Metric": "Total Vehicles", "Count": st_app.vehicles})
        rows.append({"Approach": app, "Metric": "Halted Queue", "Count": st_app.queue})
    bar_df = pd.DataFrame(rows)
    fig = px.bar(
        bar_df,
        x="Approach",
        y="Count",
        color="Metric",
        barmode="group",
        color_discrete_map={"Total Vehicles": "#38bdf8", "Halted Queue": "#f97316"},
        title="Current Approach Load",
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def build_feature_importance_chart(items: list[dict[str, Any]], title: str) -> go.Figure:
    """Horizontal bar chart of Random Forest feature importances."""
    imp_df = pd.DataFrame(items[:10]).sort_values("importance", ascending=True)
    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        title=title,
        color="importance",
        color_continuous_scale="Tealgrn",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False)
    return fig


def build_confusion_matrix_chart(labels: list[str], matrix: list[list[int]]) -> go.Figure:
    """Plotly heatmap for Random Forest congestion classifier confusion matrix."""
    fig = px.imshow(
        matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Congestion", y="True Congestion", color="Samples"),
        title="Congestion Classifier Confusion Matrix",
    )
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def build_actual_vs_pred_chart(scatter_samples: dict[str, list[float]]) -> go.Figure:
    """Scatter plot comparing true vs Random Forest predicted green durations."""
    actual = scatter_samples["actual"]
    pred = scatter_samples["predicted"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=actual,
            y=pred,
            mode="markers",
            name="Test Samples",
            marker=dict(size=6, color="#38bdf8", opacity=0.65),
        )
    )
    lo = min(actual + pred)
    hi = max(actual + pred)
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Ideal Fit (y=x)",
            line=dict(color="#ef4444", dash="dash"),
        )
    )
    fig.update_layout(
        title="Random Forest Regressor: Actual vs. Predicted Green Time (s)",
        xaxis_title="Actual Optimal Green (s)",
        yaxis_title="Predicted Green (s)",
        height=360,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig
