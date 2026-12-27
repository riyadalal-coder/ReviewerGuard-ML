"""Interactive dark-navy Plotly charts for ReviewerGuard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import THEME

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(19, 28, 49, 0.55)",
    font=dict(color=THEME["text_primary"], family="Inter, Segoe UI, sans-serif", size=12),
    margin=dict(l=30, r=20, t=45, b=35),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=THEME["text_secondary"])),
)


def _style_axes(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig


def chart_normal_vs_outlier_donut(reviewer_df: pd.DataFrame) -> go.Figure:
    counts = reviewer_df["final_classification"].value_counts().reset_index()
    counts.columns = ["Classification", "Count"]
    color_map = {"Normal": THEME["success"], "Potential Outlier": THEME["danger"]}
    fig = px.pie(
        counts,
        names="Classification",
        values="Count",
        hole=0.58,
        color="Classification",
        color_discrete_map=color_map,
        title="Normal vs Potential Outlier Reviewers",
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def chart_rating_distribution(reviewer_df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        reviewer_df,
        x="avg_rating",
        color="final_classification",
        nbins=20,
        barmode="overlay",
        color_discrete_map={"Normal": THEME["accent_cyan"], "Potential Outlier": THEME["danger"]},
        title="Reviewer Average Rating Distribution",
        labels={"avg_rating": "Average Rating (★)", "final_classification": "Status"},
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    return _style_axes(fig)


def chart_activity_timeline(timeline_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timeline_df["period"],
            y=timeline_df["review_count"],
            mode="lines+markers",
            name="Reviews",
            line=dict(color=THEME["accent_blue"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.15)",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Reviewer Activity Timeline",
        xaxis_title="Period",
        yaxis_title="Review Count",
    )
    return _style_axes(fig)


def chart_isolation_forest_scatter(reviewer_df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        reviewer_df,
        x="pca_1",
        y="pca_2",
        color="if_result",
        size="total_reviews",
        hover_data=["reviewer_id", "avg_rating", "review_frequency_per_day", "anomaly_score_0_100"],
        color_discrete_map={"Normal": THEME["accent_cyan"], "Potential Outlier": THEME["danger"]},
        title="Isolation Forest Anomaly Scatter Plot (PCA Projection)",
        labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2", "if_result": "Isolation Forest"},
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    return _style_axes(fig)


def chart_anomaly_score_distribution(reviewer_df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        reviewer_df,
        x="anomaly_score_0_100",
        color="if_result",
        nbins=25,
        color_discrete_map={"Normal": THEME["accent_blue"], "Potential Outlier": THEME["danger"]},
        title="0–100 Behavioural Anomaly Score Distribution",
        labels={"anomaly_score_0_100": "Behavioural Anomaly Score (0–100)", "if_result": "Isolation Forest"},
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    return _style_axes(fig)


def chart_dbscan_clusters(reviewer_df: pd.DataFrame) -> go.Figure:
    df = reviewer_df.copy()
    df["Cluster Label"] = np.where(
        df["dbscan_cluster"] == -1,
        "Noise (-1)",
        "Cluster " + df["dbscan_cluster"].astype(str),
    )
    fig = px.scatter(
        df,
        x="pca_1",
        y="pca_2",
        color="Cluster Label",
        symbol="dbscan_result",
        hover_data=["reviewer_id", "total_reviews", "avg_rating", "anomaly_score_0_100"],
        title="DBSCAN Density-Based Cluster Visualization",
        labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2"},
    )
    fig.update_layout(**PLOTLY_LAYOUT)
    return _style_axes(fig)


def chart_model_comparison(model_metrics: dict[str, dict[str, float]]) -> go.Figure:
    rows = []
    for model_name, m in model_metrics.items():
        for metric_name, val in m.items():
            rows.append(
                {
                    "Model": model_name,
                    "Metric": metric_name.replace("_", " ").title(),
                    "Score (%)": round(val * 100, 2),
                }
            )
    mdf = pd.DataFrame(rows)
    fig = px.bar(
        mdf,
        x="Model",
        y="Score (%)",
        color="Metric",
        barmode="group",
        title="Base Models vs Stacking Classifier Performance",
        color_discrete_sequence=[THEME["accent_blue"], THEME["accent_cyan"], THEME["accent_indigo"], THEME["success"]],
    )
    fig.update_layout(**PLOTLY_LAYOUT, yaxis_range=[0, 105])
    return _style_axes(fig)


def chart_confusion_matrix(cm: np.ndarray) -> go.Figure:
    labels = ["Normal (0)", "Potential Outlier (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Stacking Classifier Confusion Matrix (Held-Out Test Set)",
    )
    fig.update_layout(**PLOTLY_LAYOUT, xaxis_title="Predicted", yaxis_title="Actual")
    return fig
