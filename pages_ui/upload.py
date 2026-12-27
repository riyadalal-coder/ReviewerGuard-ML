"""CSV Dataset Upload, Validation, Quality Inspection, and Analysis Trigger."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import DEFAULT_CONFIG, SAMPLE_DATA_PATH
from src.data_processor import clean_and_inspect_dataset
from src.database import save_analysis_run
from src.feature_engineering import extract_reviewer_features
from src.stacking_model import run_full_analysis


def _execute_backend_pipeline(raw_df: pd.DataFrame, dataset_name: str) -> None:
    """Run cleaning, feature extraction, anomaly detection, and stacking classifier."""
    cleaned_df, quality, validation = clean_and_inspect_dataset(raw_df)
    if not validation.is_valid or cleaned_df.empty:
        for err in validation.errors:
            st.error(err)
        return

    with st.spinner("Extracting reviewer features and running ML pipeline (Isolation Forest, DBSCAN, Stacking)..."):
        reviewer_features = extract_reviewer_features(cleaned_df)
        cfg = st.session_state.get("ml_config", DEFAULT_CONFIG)
        bundle = run_full_analysis(reviewer_features, cfg)

        st.session_state["raw_df"] = raw_df
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["quality_report"] = quality
        st.session_state["validation_result"] = validation
        st.session_state["analysis_bundle"] = bundle
        st.session_state["dataset_name"] = dataset_name

        # Persist to SQLite
        total_rev = len(bundle.reviewer_df)
        normal_cnt = int((bundle.reviewer_df["final_classification"] == "Normal").sum())
        outlier_cnt = int((bundle.reviewer_df["final_classification"] == "Potential Outlier").sum())
        acc = (
            bundle.model_metrics["Stacking Classifier"]["accuracy"]
            if bundle.supervised_trained and "Stacking Classifier" in bundle.model_metrics
            else None
        )
        kpis = {
            "total_reviews": len(cleaned_df),
            "total_reviewers": total_rev,
            "normal_reviewers": normal_cnt,
            "potential_outliers": outlier_cnt,
            "outlier_percentage": round((outlier_cnt / max(total_rev, 1)) * 100, 2),
            "supervised_trained": bundle.supervised_trained,
            "model_accuracy": acc,
        }
        save_analysis_run(
            dataset_name=dataset_name,
            kpis=kpis,
            reviewer_df=bundle.reviewer_df,
            summary_extra={"status": bundle.supervised_status_message},
        )

    st.success(f"Analysis complete for `{dataset_name}`! Results saved to SQLite.")


def render_upload_page() -> None:
    """Render the CSV Dataset Upload page."""
    st.markdown("## Upload TripAdvisor Dataset")
    st.caption(
        "Upload a CSV containing `reviewer_id`, `rating`, `review_date`, `review_text` "
        "(optional: `helpful_votes`, and optional `label` / `is_outlier` for supervised Stacking Classifier)."
    )

    col_up, col_sample = st.columns([2.2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Drag and drop your TripAdvisor CSV file or click Browse files",
            type=["csv"],
            help="Required columns: reviewer_id, rating, review_date, review_text",
        )
    with col_sample:
        st.markdown("<br>", unsafe_allow_html=True)
        use_sample = st.button(
            "Load Sample TripAdvisor CSV",
            use_container_width=True,
            help="Loads the included realistic TripAdvisor dataset with both normal and outlier behaviour patterns.",
        )

    raw_df = None
    dataset_name = None
    file_size_kb = None

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            dataset_name = uploaded_file.name
            file_size_kb = round(uploaded_file.size / 1024.0, 2)
            st.session_state["pending_raw_df"] = raw_df
            st.session_state["pending_dataset_name"] = dataset_name
            st.session_state["pending_file_size_kb"] = file_size_kb
        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            return
    elif use_sample:
        if SAMPLE_DATA_PATH.exists():
            raw_df = pd.read_csv(SAMPLE_DATA_PATH)
            dataset_name = SAMPLE_DATA_PATH.name
            file_size_kb = round(SAMPLE_DATA_PATH.stat().st_size / 1024.0, 2)
            st.session_state["pending_raw_df"] = raw_df
            st.session_state["pending_dataset_name"] = dataset_name
            st.session_state["pending_file_size_kb"] = file_size_kb
        else:
            st.error("Sample dataset not found.")
            return
    elif "pending_raw_df" in st.session_state:
        raw_df = st.session_state["pending_raw_df"]
        dataset_name = st.session_state["pending_dataset_name"]
        file_size_kb = st.session_state["pending_file_size_kb"]

    if raw_df is None:
        st.info("Upload a CSV file or click **Load Sample TripAdvisor CSV** to inspect dataset quality and run analysis.")
        return

    cleaned_df, quality, validation = clean_and_inspect_dataset(raw_df)

    # Validation Messages
    if not validation.is_valid:
        for err in validation.errors:
            st.error(err)
        return
    for warn in validation.warnings:
        st.warning(warn)

    # File & Dataset Quality Metrics
    st.markdown("### Dataset Quality & Summary")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Filename", dataset_name[:18] + ("…" if len(dataset_name) > 18 else ""))
    m2.metric("File Size", f"{file_size_kb} KB")
    m3.metric("Total Records", f"{quality.raw_rows:,}")
    m4.metric("Unique Reviewers", f"{quality.unique_reviewers_raw:,}")
    m5.metric("Missing Values", f"{quality.total_missing_values:,}")
    m6.metric("Duplicate Rows", f"{quality.duplicate_rows:,}")

    with st.expander("Detailed Cleaning & Quality Breakdown", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Cleaned Valid Rows", f"{quality.cleaned_rows:,}")
        q2.metric("Invalid Ratings Removed", f"{quality.invalid_rating_rows:,}")
        q3.metric("Invalid Dates Removed", f"{quality.invalid_date_rows:,}")
        q4.metric("Empty Text Removed", f"{quality.empty_text_rows:,}")
        st.write("Missing values per column:", quality.missing_values_by_col)

    st.markdown("### Dataset Preview (First 20 Rows)")
    st.dataframe(raw_df.head(20), use_container_width=True, hide_index=True)

    if st.button("Start Analysis", type="primary", use_container_width=True):
        _execute_backend_pipeline(raw_df, dataset_name)
