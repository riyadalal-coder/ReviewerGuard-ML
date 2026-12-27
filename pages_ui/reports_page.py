"""Reports & Analytics page: CSV/PDF downloads and SQLite run history."""

from __future__ import annotations

import streamlit as st

from src.database import get_analysis_history
from src.report_generator import generate_csv_report, generate_pdf_report


def render_reports_page() -> None:
    """Render the Reports & Analytics page."""
    st.markdown("## Reports & Analytics")
    bundle = st.session_state.get("analysis_bundle")
    cleaned_df = st.session_state.get("cleaned_df")
    dataset_name = st.session_state.get("dataset_name", "dataset.csv")

    if bundle is not None and cleaned_df is not None:
        df = bundle.reviewer_df
        total_rev = len(df)
        normal_cnt = int((df["final_classification"] == "Normal").sum())
        outlier_cnt = int((df["final_classification"] == "Potential Outlier").sum())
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
            "model_accuracy": acc,
        }

        st.markdown("### Export Current Analysis")
        col1, col2 = st.columns(2)
        with col1:
            csv_bytes = generate_csv_report(df)
            st.download_button(
                label="Download CSV Report",
                data=csv_bytes,
                file_name=f"ReviewerGuard_Report_{dataset_name}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )
        with col2:
            pdf_bytes = generate_pdf_report(
                dataset_name=dataset_name,
                kpis=kpis,
                reviewer_df=df,
                model_metrics=bundle.model_metrics,
                supervised_trained=bundle.supervised_trained,
            )
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"ReviewerGuard_Report_{dataset_name}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
    else:
        st.info("Run an analysis on **Upload Dataset** to generate downloadable CSV and PDF reports.")

    st.markdown("---")
    st.markdown("### Saved Analysis Run History (SQLite)")
    history_df = get_analysis_history()
    if history_df.empty:
        st.caption("No saved analysis runs in SQLite yet.")
    else:
        st.dataframe(history_df, use_container_width=True, hide_index=True)
