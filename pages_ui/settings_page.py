"""Settings page: ML Hyperparameters, Joblib Model Save/Load, and Database Reset."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_CONFIG, MODELS_DIR
from src.database import clear_analysis_history
from src.stacking_model import load_model_bundle, save_model_bundle


def render_settings_page() -> None:
    """Render the Settings & Model Management page."""
    st.markdown("## Settings & Model Management")

    cfg = dict(st.session_state.get("ml_config", DEFAULT_CONFIG))

    st.markdown("### Machine Learning Hyperparameters")
    with st.form("ml_settings_form"):
        c1, c2 = st.columns(2)
        with c1:
            if_contam = st.slider(
                "Isolation Forest Contamination",
                min_value=0.02,
                max_value=0.30,
                value=float(cfg["if_contamination"]),
                step=0.01,
            )
            if_est = st.number_input(
                "Isolation Forest Estimators",
                min_value=50,
                max_value=500,
                value=int(cfg["if_n_estimators"]),
                step=50,
            )
            test_size = st.slider(
                "Supervised Test Split Ratio",
                min_value=0.15,
                max_value=0.40,
                value=float(cfg["test_size"]),
                step=0.05,
            )
        with c2:
            db_eps = st.slider(
                "DBSCAN Epsilon (eps)",
                min_value=0.5,
                max_value=4.0,
                value=float(cfg["dbscan_eps"]),
                step=0.1,
            )
            db_min = st.number_input(
                "DBSCAN Min Samples",
                min_value=2,
                max_value=15,
                value=int(cfg["dbscan_min_samples"]),
                step=1,
            )
            cv_folds = st.number_input(
                "Stacking Stratified CV Folds",
                min_value=2,
                max_value=10,
                value=int(cfg["cv_folds"]),
                step=1,
            )

        if st.form_submit_button("Save Hyperparameters", type="primary"):
            st.session_state["ml_config"] = {
                "if_contamination": if_contam,
                "if_n_estimators": int(if_est),
                "dbscan_eps": db_eps,
                "dbscan_min_samples": int(db_min),
                "test_size": test_size,
                "cv_folds": int(cv_folds),
                "random_state": int(cfg["random_state"]),
            }
            st.success("Hyperparameters updated! Re-run analysis on Upload Dataset to apply.")

    st.markdown("---")
    st.markdown("### Model Persistence (Joblib)")
    m1, m2 = st.columns(2)
    with m1:
        if st.button("Save Current Models to Disk", use_container_width=True):
            bundle = st.session_state.get("analysis_bundle")
            if bundle is None:
                st.warning("No trained models in session yet. Run analysis first.")
            else:
                saved_path = save_model_bundle(bundle)
                st.success(f"Models saved to `{saved_path}`.")
    with m2:
        if st.button("Load Saved Models from Disk", use_container_width=True):
            loaded = load_model_bundle()
            if loaded is None:
                st.warning(f"No saved bundle found in `{MODELS_DIR}`.")
            else:
                st.success(
                    f"Loaded saved model bundle (Supervised trained: {loaded.get('supervised_trained')})."
                )
                if loaded.get("model_metrics"):
                    st.json(loaded["model_metrics"])

    st.markdown("---")
    st.markdown("### Workspace & Database Maintenance")
    if st.button("Clear Analysis History (SQLite)", type="secondary"):
        clear_analysis_history()
        st.success("Cleared saved analysis runs from SQLite.")
