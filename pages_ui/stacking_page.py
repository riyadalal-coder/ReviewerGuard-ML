"""Stacking Classifier Analysis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import chart_confusion_matrix, chart_model_comparison


def _render_architecture_diagram() -> None:
    """Render a clean HTML/SVG flow diagram of the Stacking Classifier architecture."""
    st.markdown(
        """
        <div class="rg-card" style="text-align:center; padding:1.25rem;">
            <div style="font-weight:700; color:#38BDF8; margin-bottom:0.85rem; font-size:1rem;">
                Leak-Free Stacking Classifier Architecture (Out-of-Fold Stratified CV)
            </div>
            <div style="display:flex; flex-wrap:wrap; justify-content:center; align-items:center; gap:0.75rem;">
                <div style="background:#0F172A; border:1px solid #334155; border-radius:10px; padding:10px 14px; min-width:170px;">
                    <div style="color:#94A3B8; font-size:0.75rem;">INPUT FEATURES</div>
                    <div style="color:#F8FAFC; font-weight:600; font-size:0.85rem;">Behavioural + IF + DBSCAN</div>
                </div>
                <div style="color:#38BDF8; font-size:1.3rem;">➔</div>
                <div style="display:flex; flex-direction:column; gap:6px;">
                    <div style="background:#1E293B; border:1px solid #3B82F6; border-radius:8px; padding:6px 14px; color:#F8FAFC; font-size:0.82rem;">
                        Base 1: Random Forest
                    </div>
                    <div style="background:#1E293B; border:1px solid #06B6D4; border-radius:8px; padding:6px 14px; color:#F8FAFC; font-size:0.82rem;">
                        Base 2: Support Vector Machine
                    </div>
                    <div style="background:#1E293B; border:1px solid #6366F1; border-radius:8px; padding:6px 14px; color:#F8FAFC; font-size:0.82rem;">
                        Base 3: K-Nearest Neighbors
                    </div>
                </div>
                <div style="color:#38BDF8; font-size:1.3rem;">➔</div>
                <div style="background:#0F172A; border:1px solid #10B981; border-radius:10px; padding:10px 16px; min-width:180px;">
                    <div style="color:#10B981; font-size:0.75rem;">META-CLASSIFIER</div>
                    <div style="color:#F8FAFC; font-weight:700; font-size:0.88rem;">Logistic Regression</div>
                </div>
                <div style="color:#38BDF8; font-size:1.3rem;">➔</div>
                <div style="background:#0F172A; border:1px solid #F59E0B; border-radius:10px; padding:10px 14px;">
                    <div style="color:#F59E0B; font-size:0.75rem;">OUTPUT</div>
                    <div style="color:#F8FAFC; font-weight:600; font-size:0.85rem;">Normal / Potential Outlier</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stacking_page() -> None:
    """Render the Stacking Classifier Analysis page."""
    st.markdown("## Stacking Classifier Analysis")
    _render_architecture_diagram()
    st.markdown("<br>", unsafe_allow_html=True)

    bundle = st.session_state.get("analysis_bundle")
    if bundle is None:
        st.warning("No dataset analyzed yet. Please go to **Upload Dataset** and run analysis first.")
        return

    if not bundle.supervised_trained:
        st.warning(
            f"**Supervised Stacking Classifier Not Trained:** {bundle.supervised_status_message}\n\n"
            "ReviewerGuard never fabricates accuracy or classification metrics when ground-truth labels "
            "are missing or insufficient. You can inspect the unsupervised Isolation Forest and DBSCAN "
            "results on the **Anomaly Detection** and **Reviewer Analysis** pages, or upload a dataset "
            "that includes a `label` / `is_outlier` column (such as the included sample dataset)."
        )
        return

    st.success(bundle.supervised_status_message)

    stack_m = bundle.model_metrics["Stacking Classifier"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Training Size", f"{bundle.train_size:,}")
    k2.metric("Testing Size", f"{bundle.test_size:,}")
    k3.metric("Accuracy", f"{stack_m['accuracy']*100:.2f}%")
    k4.metric("Precision", f"{stack_m['precision']*100:.2f}%")
    k5.metric("Recall", f"{stack_m['recall']*100:.2f}%")
    k6.metric("F1-Score", f"{stack_m['f1_score']*100:.2f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_model_comparison(bundle.model_metrics), use_container_width=True)
    with c2:
        if bundle.confusion_mat is not None:
            st.plotly_chart(chart_confusion_matrix(bundle.confusion_mat), use_container_width=True)

    st.markdown("### Model Metrics Comparison Table (Held-Out Test Set)")
    comp_rows = [
        {
            "Model": name,
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Precision (%)": round(m["precision"] * 100, 2),
            "Recall (%)": round(m["recall"] * 100, 2),
            "F1-Score (%)": round(m["f1_score"] * 100, 2),
        }
        for name, m in bundle.model_metrics.items()
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    with st.expander("Detailed Classification Report (Stacking Classifier)", expanded=True):
        st.code(bundle.classification_rep, language="text")

    st.markdown("### Final Reviewer Classifications")
    cols = [
        "reviewer_id",
        "anomaly_score_0_100",
        "if_result",
        "dbscan_result",
        "outlier_probability",
        "final_classification",
        "explanation",
    ]
    st.dataframe(
        bundle.reviewer_df[cols].sort_values("outlier_probability", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
