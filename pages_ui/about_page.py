"""About Project & Dataset Preparation Guide page."""

from __future__ import annotations

import streamlit as st


def render_about_page() -> None:
    """Render the About Project page."""
    st.markdown("## About ReviewerGuard")
    st.markdown(
        """
        **ReviewerGuard – Identifying Outlier Reviewers on TripAdvisor Using Isolation Forest,
        DBSCAN and Stacking Classifier** is a complete Machine Learning analytics application
        designed to surface unusual reviewer behaviour patterns for human review.
        """
    )

    st.markdown("### 1. Machine Learning Pipeline")
    st.markdown(
        """
        1. **Dataset Validation & Cleaning:** Validates required columns (`reviewer_id`, `rating`,
           `review_date`, `review_text`), handles optional `helpful_votes` and optional `label`,
           removes exact duplicates, and filters invalid ratings/dates.
        2. **Reviewer Feature Extraction:** Aggregates review-level records into 11 behavioural
           features per reviewer (review count, average rating, rating standard deviation, extreme
           rating ratio, review frequency per day, active span, average & std review length, and
           average helpful votes).
        3. **Unsupervised Anomaly Detection:**
           - **Isolation Forest** isolates rare feature combinations via random partitioning.
           - **DBSCAN** groups dense reviewer clusters and marks isolated points as density noise (`-1`).
           - Combines both with behavioural z-scores into an interpretable **0–100 Behavioural Anomaly Score**.
        4. **Leak-Free Stacking Classifier:**
           - When sufficient ground-truth labels are present, splits reviewers into stratified train/test sets.
           - Fits preprocessing, Isolation Forest, and DBSCAN **only on training data** before transforming test data.
           - Trains **Random Forest**, **Support Vector Machine (RBF)**, and **K-Nearest Neighbors** as base models,
             and **Logistic Regression** as the meta-classifier using out-of-fold `StratifiedKFold` predictions.
        """
    )

    st.markdown("### 2. CSV Dataset Preparation Instructions")
    st.code(
        "reviewer_id,rating,review_date,review_text,helpful_votes,label\n"
        "REV_001,4.0,2025-02-14,\"Great hotel near the beach, clean rooms.\",3,0\n"
        "REV_002,5.0,2025-03-01,\"Best ever!!\",0,1",
        language="csv",
    )

    st.markdown("### 3. Ethical & Responsible Interpretation")
    st.info(
        "An anomaly score or **Potential Outlier** flag indicates that a reviewer's statistical "
        "behaviour differs from typical patterns and **Requires Investigation**. It is never "
        "treated as proof of fake or fraudulent activity."
    )
