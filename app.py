"""ReviewerGuard — Main Streamlit Application Entrypoint."""

from __future__ import annotations

import streamlit as st

from pages_ui.about_page import render_about_page
from pages_ui.anomaly_page import render_anomaly_page
from pages_ui.dashboard import render_dashboard_page
from pages_ui.login import render_login_page
from pages_ui.reports_page import render_reports_page
from pages_ui.reviewer_analysis import render_reviewer_analysis_page
from pages_ui.settings_page import render_settings_page
from pages_ui.stacking_page import render_stacking_page
from pages_ui.upload import render_upload_page
from src.config import APP_SUBTITLE, APP_TITLE, DEFAULT_CONFIG, THEME
from src.database import init_db

st.set_page_config(
    page_title=f"{APP_TITLE} — {APP_SUBTITLE}",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply dark-navy & cyan SaaS dashboard styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME["bg_primary"]};
            color: {THEME["text_primary"]};
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {THEME["bg_secondary"]};
            border-right: 1px solid {THEME["border"]};
        }}
        .rg-card {{
            background-color: {THEME["bg_card"]};
            border: 1px solid {THEME["border"]};
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 18px rgba(0,0,0,0.28);
        }}
        .rg-card-title {{
            color: {THEME["accent_cyan"]};
            font-weight: 700;
            font-size: 0.98rem;
            margin-bottom: 0.35rem;
        }}
        .rg-kpi-card {{
            background: linear-gradient(145deg, {THEME["bg_card"]} 0%, #0D1426 100%);
            border: 1px solid {THEME["border"]};
            border-radius: 14px;
            padding: 1rem 1.05rem;
            box-shadow: 0 4px 14px rgba(0,0,0,0.25);
        }}
        .rg-kpi-label {{
            color: {THEME["text_secondary"]};
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .rg-kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0.2rem 0;
        }}
        .rg-kpi-sub {{
            color: {THEME["text_secondary"]};
            font-size: 0.75rem;
        }}
        div[data-testid="stMetric"] {{
            background-color: {THEME["bg_card"]};
            border: 1px solid {THEME["border"]};
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


NAV_ITEMS = [
    "Dashboard",
    "Upload Dataset",
    "Reviewer Analysis",
    "Anomaly Detection",
    "Stacking Classifier",
    "Reports & Analytics",
    "Settings",
    "About",
]


def main() -> None:
    """Run the ReviewerGuard Streamlit application."""
    init_db()
    _inject_custom_css()

    if "ml_config" not in st.session_state:
        st.session_state["ml_config"] = dict(DEFAULT_CONFIG)
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"

    user = st.session_state.get("user")
    if not user:
        render_login_page()
        return

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding:0.4rem 0 0.8rem 0;">
                <div style="font-size:1.35rem; font-weight:800; color:{THEME['accent_cyan']};">
                    🛡️ {APP_TITLE}
                </div>
                <div style="font-size:0.78rem; color:{THEME['text_secondary']};">
                    TripAdvisor Outlier Analytics
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["nav_page"])
            if st.session_state["nav_page"] in NAV_ITEMS
            else 0,
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("---")
        st.caption(f"Signed in as **{user['full_name']}** (`{user['role']}`)")
        if st.button("Sign Out", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    page_map = {
        "Dashboard": render_dashboard_page,
        "Upload Dataset": render_upload_page,
        "Reviewer Analysis": render_reviewer_analysis_page,
        "Anomaly Detection": render_anomaly_page,
        "Stacking Classifier": render_stacking_page,
        "Reports & Analytics": render_reports_page,
        "Settings": render_settings_page,
        "About": render_about_page,
    }
    page_map[selected]()


if __name__ == "__main__":
    main()
