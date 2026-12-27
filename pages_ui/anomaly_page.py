"""Anomaly Detection page: Isolation Forest + DBSCAN + Comparison Table."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.charts import (
    chart_anomaly_score_distribution,
    chart_dbscan_clusters,
    chart_isolation_forest_scatter,
)


def render_anomaly_page() -> None:
    """Render the Isolation Forest & DBSCAN Anomaly Detection page."""
    st.markdown("## Anomaly Detection Analysis")
    bundle = st.session_state.get("analysis_bundle")

    if bundle is None:
        st.warning("No dataset analyzed yet. Please go to **Upload Dataset** and run analysis first.")
        return

    df = bundle.reviewer_df.copy()

    # =========================================================================
    # SECTION 1: ISOLATION FOREST
    # =========================================================================
    st.markdown("### Section 1: Isolation Forest (Unsupervised Anomaly Detection)")
    st.info(
        "**How Isolation Forest works:** Isolation Forest builds an ensemble of random binary trees "
        "to partition reviewer feature space. Reviewers with unusual combinations of review frequency, "
        "rating extremity, or text length require fewer splits to isolate, yielding shorter path lengths "
        "and higher anomaly scores."
    )

    total_analysed = len(df)
    if_outliers = int((df["if_is_outlier"] == 1).sum())
    if_normals = total_analysed - if_outliers

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Reviewers Analysed", f"{total_analysed:,}")
    c2.metric("Potential Outliers (IF)", f"{if_outliers:,}")
    c3.metric("Normal Reviewers (IF)", f"{if_normals:,}")

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(chart_anomaly_score_distribution(df), use_container_width=True)
    with ch2:
        st.plotly_chart(chart_isolation_forest_scatter(df), use_container_width=True)

    st.markdown("---")

    # =========================================================================
    # SECTION 2: DBSCAN
    # =========================================================================
    st.markdown("### Section 2: DBSCAN (Density-Based Clustering & Noise Detection)")
    st.info(
        "**How DBSCAN works:** Density-Based Spatial Clustering of Applications with Noise (DBSCAN) "
        "groups reviewers who share dense neighbourhoods in standardized behavioural feature space. "
        "Reviewers who do not belong to any dense cluster within radius `eps` are marked as noise (`-1`), "
        "indicating atypical behaviour that requires investigation."
    )

    n_clusters = bundle.unsupervised_pipeline.n_clusters
    noise_cnt = int((df["dbscan_is_noise"] == 1).sum())
    clustered_cnt = total_analysed - noise_cnt

    d1, d2, d3 = st.columns(3)
    d1.metric("Total Clusters", f"{n_clusters:,}")
    d2.metric("Noise Points (-1)", f"{noise_cnt:,}")
    d3.metric("Clustered Reviewers", f"{clustered_cnt:,}")

    st.plotly_chart(chart_dbscan_clusters(df), use_container_width=True)

    st.markdown("---")

    # =========================================================================
    # MULTI-ALGORITHM COMPARISON TABLE
    # =========================================================================
    st.markdown("### Isolation Forest vs DBSCAN Comparison")
    df["Flagged By"] = np.select(
        [
            (df["if_is_outlier"] == 1) & (df["dbscan_is_noise"] == 1),
            (df["if_is_outlier"] == 1) & (df["dbscan_is_noise"] == 0),
            (df["if_is_outlier"] == 0) & (df["dbscan_is_noise"] == 1),
        ],
        ["Both (IF + DBSCAN)", "Isolation Forest Only", "DBSCAN Only"],
        default="Neither (Normal)",
    )

    summary_counts = df["Flagged By"].value_counts().reset_index()
    summary_counts.columns = ["Agreement Category", "Reviewer Count"]
    st.dataframe(summary_counts, use_container_width=True, hide_index=True)

    comp_cols = [
        "reviewer_id",
        "anomaly_score_0_100",
        "if_result",
        "dbscan_result",
        "Flagged By",
        "final_classification",
    ]
    st.dataframe(
        df[comp_cols].sort_values("anomaly_score_0_100", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
