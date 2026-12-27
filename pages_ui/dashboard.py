"""Main Dashboard page with 6 KPI cards, 6 interactive charts, and recent activity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    chart_activity_timeline,
    chart_dbscan_clusters,
    chart_isolation_forest_scatter,
    chart_model_comparison,
    chart_normal_vs_outlier_donut,
    chart_rating_distribution,
)
from src.feature_engineering import build_activity_timeline


def _build_design_preview_data() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Generate clearly labeled placeholder data ONLY for initial design preview."""
    rng = np.random.default_rng(7)
    n = 60
    is_out = np.array([1] * 8 + [0] * (n - 8))
    df = pd.DataFrame(
        {
            "reviewer_id": [f"PREVIEW_U{i:03d}" for i in range(1, n + 1)],
            "total_reviews": np.where(is_out == 1, rng.integers(8, 22, n), rng.integers(1, 7, n)),
            "avg_rating": np.where(is_out == 1, rng.choice([1.0, 5.0], n), rng.uniform(3.0, 4.6, n)).round(2),
            "review_frequency_per_day": np.where(is_out == 1, rng.uniform(2.0, 5.0, n), rng.uniform(0.05, 0.5, n)).round(2),
            "avg_review_length": np.where(is_out == 1, rng.integers(15, 45, n), rng.integers(90, 260, n)),
            "if_result": np.where(is_out == 1, "Potential Outlier", "Normal"),
            "dbscan_cluster": np.where(is_out == 1, -1, rng.integers(0, 3, n)),
            "dbscan_result": np.where(is_out == 1, "Noise (Outlier)", "Clustered"),
            "final_classification": np.where(is_out == 1, "Potential Outlier", "Normal"),
            "anomaly_score_0_100": np.where(is_out == 1, rng.uniform(72, 96, n), rng.uniform(5, 35, n)).round(1),
            "pca_1": np.where(is_out == 1, rng.normal(2.8, 0.6, n), rng.normal(-0.4, 0.7, n)),
            "pca_2": np.where(is_out == 1, rng.normal(2.1, 0.6, n), rng.normal(-0.2, 0.6, n)),
        }
    )
    dates = pd.date_range("2025-01-01", periods=12, freq="ME")
    timeline = pd.DataFrame({"period": dates, "review_count": rng.integers(18, 55, 12)})
    preview_metrics = {
        "Random Forest": {"accuracy": 0.90, "precision": 0.88, "recall": 0.85, "f1_score": 0.86},
        "SVM": {"accuracy": 0.87, "precision": 0.84, "recall": 0.82, "f1_score": 0.83},
        "KNN": {"accuracy": 0.84, "precision": 0.80, "recall": 0.79, "f1_score": 0.79},
        "Stacking Classifier": {"accuracy": 0.93, "precision": 0.92, "recall": 0.90, "f1_score": 0.91},
    }
    preview_kpis = {
        "total_reviewers": n,
        "total_reviews": int(df["total_reviews"].sum()),
        "normal_reviewers": int((df["final_classification"] == "Normal").sum()),
        "potential_outliers": int((df["final_classification"] == "Potential Outlier").sum()),
        "outlier_percentage": round(8 / n * 100, 2),
        "model_accuracy": 0.93,
    }
    return df, timeline, preview_metrics, preview_kpis


def _render_kpi_card(title: str, value: str, subtitle: str, accent: str = "#38BDF8") -> None:
    st.markdown(
        f"""
        <div class="rg-kpi-card">
            <div class="rg-kpi-label">{title}</div>
            <div class="rg-kpi-value" style="color:{accent};">{value}</div>
            <div class="rg-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard_page() -> None:
    """Render the Main Dashboard."""
    bundle = st.session_state.get("analysis_bundle")
    cleaned_df = st.session_state.get("cleaned_df")
    dataset_name = st.session_state.get("dataset_name", "No dataset uploaded")

    st.markdown("## Dashboard Overview")

    if bundle is None or cleaned_df is None:
        st.info(
            "**Design Preview Mode (Placeholder Data):** No dataset has been analyzed yet. "
            "The charts and KPIs below show a realistic layout preview. Go to **Upload Dataset** "
            "to upload your TripAdvisor CSV (or load the included sample dataset) to see actual ML results."
        )
        if st.button("Go to Upload Dataset", type="primary"):
            st.session_state["nav_page"] = "Upload Dataset"
            st.rerun()
        reviewer_df, timeline_df, model_metrics, kpis = _build_design_preview_data()
        acc_display = f"{kpis['model_accuracy']*100:.1f}% (Preview)"
        supervised_trained = True
    else:
        reviewer_df = bundle.reviewer_df
        timeline_df = build_activity_timeline(cleaned_df)
        model_metrics = bundle.model_metrics
        supervised_trained = bundle.supervised_trained
        total_reviewers = len(reviewer_df)
        normal_cnt = int((reviewer_df["final_classification"] == "Normal").sum())
        outlier_cnt = int((reviewer_df["final_classification"] == "Potential Outlier").sum())
        acc_val = (
            model_metrics["Stacking Classifier"]["accuracy"]
            if supervised_trained and "Stacking Classifier" in model_metrics
            else None
        )
        kpis = {
            "total_reviewers": total_reviewers,
            "total_reviews": len(cleaned_df),
            "normal_reviewers": normal_cnt,
            "potential_outliers": outlier_cnt,
            "outlier_percentage": round((outlier_cnt / max(total_reviewers, 1)) * 100, 2),
            "model_accuracy": acc_val,
        }
        acc_display = f"{acc_val*100:.1f}%" if acc_val is not None else "Unsupervised"
        st.success(f"Showing **Actual Analysis Results** for `{dataset_name}`.")

    # 6 KPI Cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _render_kpi_card("Total Reviewers", f"{kpis['total_reviewers']:,}", "Unique profiles", "#38BDF8")
    with c2:
        _render_kpi_card("Total Reviews", f"{kpis['total_reviews']:,}", "Cleaned records", "#60A5FA")
    with c3:
        _render_kpi_card("Normal Reviewers", f"{kpis['normal_reviewers']:,}", "Within cluster bounds", "#10B981")
    with c4:
        _render_kpi_card("Potential Outliers", f"{kpis['potential_outliers']:,}", "Requires investigation", "#EF4444")
    with c5:
        _render_kpi_card("Outlier Percentage", f"{kpis['outlier_percentage']:.1f}%", "Flagged share", "#F59E0B")
    with c6:
        _render_kpi_card("Model Accuracy", acc_display, "Stacking Classifier", "#818CF8")

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1 Charts
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(chart_normal_vs_outlier_donut(reviewer_df), use_container_width=True)
    with r1c2:
        st.plotly_chart(chart_rating_distribution(reviewer_df), use_container_width=True)

    # Row 2 Charts
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(chart_activity_timeline(timeline_df), use_container_width=True)
    with r2c2:
        st.plotly_chart(chart_isolation_forest_scatter(reviewer_df), use_container_width=True)

    # Row 3 Charts
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(chart_dbscan_clusters(reviewer_df), use_container_width=True)
    with r3c2:
        if supervised_trained and model_metrics:
            st.plotly_chart(chart_model_comparison(model_metrics), use_container_width=True)
        else:
            st.info(
                "Model Performance Comparison chart is available when a dataset with a ground-truth "
                "label column (`label` / `is_outlier`) is analyzed."
            )

    st.markdown("### Recent Reviewer Activity")
    display_cols = [
        c
        for c in [
            "reviewer_id",
            "total_reviews",
            "avg_rating",
            "review_frequency_per_day",
            "anomaly_score_0_100",
            "if_result",
            "dbscan_result",
            "final_classification",
        ]
        if c in reviewer_df.columns
    ]
    st.dataframe(
        reviewer_df[display_cols].sort_values("anomaly_score_0_100", ascending=False).head(15),
        use_container_width=True,
        hide_index=True,
    )
