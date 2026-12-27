"""Reviewer Analysis & Individual Reviewer Investigation page."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st


def render_reviewer_analysis_page() -> None:
    """Render the interactive Reviewer Analysis table and Reviewer Detail view."""
    st.markdown("## Reviewer Analysis & Investigation")
    bundle = st.session_state.get("analysis_bundle")
    cleaned_df = st.session_state.get("cleaned_df")

    if bundle is None or cleaned_df is None:
        st.warning("No dataset analyzed yet. Please go to **Upload Dataset** and click **Start Analysis**.")
        return

    df = bundle.reviewer_df.copy()

    # Search, Filter, Sort Controls
    c1, c2, c3, c4 = st.columns([1.6, 1.2, 1.2, 0.8])
    with c1:
        search_q = st.text_input("Search by Reviewer ID", placeholder="e.g., REV_0012")
    with c2:
        status_filter = st.selectbox(
            "Filter Classification",
            ["All Reviewers", "Normal", "Potential Outlier"],
        )
    with c3:
        sort_col = st.selectbox(
            "Sort By",
            [
                "anomaly_score_0_100",
                "total_reviews",
                "avg_rating",
                "rating_std",
                "review_frequency_per_day",
                "avg_review_length",
                "reviewer_id",
            ],
            index=0,
        )
    with c4:
        sort_asc = st.checkbox("Ascending", value=False)

    filtered = df
    if search_q.strip():
        filtered = filtered[
            filtered["reviewer_id"].astype(str).str.contains(search_q.strip(), case=False, na=False)
        ]
    if status_filter != "All Reviewers":
        filtered = filtered[filtered["final_classification"] == status_filter]

    filtered = filtered.sort_values(sort_col, ascending=sort_asc).reset_index(drop=True)

    # Pagination
    page_size = st.selectbox("Rows per page", [10, 25, 50, 100], index=1)
    total_rows = len(filtered)
    total_pages = max(1, math.ceil(total_rows / page_size))
    page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (page_num - 1) * page_size
    end_idx = start_idx + page_size
    page_df = filtered.iloc[start_idx:end_idx]

    st.caption(f"Showing {len(page_df)} of {total_rows} matching reviewers (Page {page_num} of {total_pages}).")

    display_map = {
        "reviewer_id": "Reviewer ID",
        "total_reviews": "Total Reviews",
        "avg_rating": "Average Rating",
        "rating_std": "Rating Variation",
        "review_frequency_per_day": "Review Frequency (/day)",
        "avg_review_length": "Avg Review Length",
        "if_result": "Isolation Forest Result",
        "dbscan_result": "DBSCAN Result",
        "final_classification": "Final Classification",
        "anomaly_score_0_100": "Anomaly Score (0-100)",
    }
    cols_to_show = [c for c in display_map if c in page_df.columns]
    table_view = page_df[cols_to_show].rename(columns=display_map)

    st.dataframe(table_view, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### Reviewer Details & Investigation")
    if filtered.empty:
        st.info("No reviewers match the current filter.")
        return

    selected_id = st.selectbox(
        "Select a Reviewer ID to inspect",
        options=filtered["reviewer_id"].tolist(),
    )
    row = filtered[filtered["reviewer_id"] == selected_id].iloc[0]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Reviewer ID", str(row["reviewer_id"]))
    k2.metric("0–100 Anomaly Score", f"{row['anomaly_score_0_100']:.1f} / 100")
    k3.metric("Total Reviews", int(row["total_reviews"]))
    k4.metric("Average Rating", f"{row['avg_rating']:.2f} ★")
    k5.metric("Final Classification", str(row["final_classification"]))

    d1, d2 = st.columns([1.2, 1.8])
    with d1:
        st.markdown("#### Behavioural Profile (Dataset Fields Only)")
        profile_df = pd.DataFrame(
            {
                "Metric": [
                    "Rating Variation (Std)",
                    "Extreme Rating Ratio (1★/5★)",
                    "Review Frequency (per day)",
                    "Active Span (days)",
                    "Average Review Length (chars)",
                    "Average Helpful Votes",
                    "Isolation Forest Result",
                    "DBSCAN Result",
                    "Prediction Source",
                ],
                "Value": [
                    f"{row['rating_std']:.3f}",
                    f"{row['extreme_rating_ratio']*100:.1f}%",
                    f"{row['review_frequency_per_day']:.3f}",
                    f"{row['active_days']:.1f}",
                    f"{row['avg_review_length']:.1f}",
                    f"{row['avg_helpful_votes']:.2f}",
                    str(row["if_result"]),
                    f"{row['dbscan_result']} (Cluster {int(row['dbscan_cluster'])})",
                    str(row.get("prediction_source", "ML Pipeline")),
                ],
            }
        )
        st.dataframe(profile_df, use_container_width=True, hide_index=True)

    with d2:
        st.markdown("#### Explainable Anomaly Assessment")
        if row["final_classification"] == "Potential Outlier":
            st.error(f"**Status: Potential Outlier — Requires Investigation**\n\n{row['explanation']}")
        else:
            st.success(f"**Status: Normal Reviewer**\n\n{row['explanation']}")

        st.markdown("#### Reviews by This Reviewer")
        rev_subset = cleaned_df[cleaned_df["reviewer_id"] == selected_id][
            ["review_date", "rating", "helpful_votes", "review_text"]
        ].sort_values("review_date", ascending=False)
        st.dataframe(rev_subset, use_container_width=True, hide_index=True)
