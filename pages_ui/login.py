"""Login and Welcome page for ReviewerGuard."""

from __future__ import annotations

import streamlit as st

from src.database import authenticate_user, register_user


def render_login_page() -> None:
    """Render the dark-navy SaaS Login & Welcome page."""
    st.markdown(
        """
        <div style="text-align:center; padding: 1.5rem 0 1rem 0;">
            <div style="display:inline-block; padding:6px 14px; border-radius:999px;
                        background:rgba(59,130,246,0.15); border:1px solid rgba(59,130,246,0.4);
                        color:#38BDF8; font-size:0.82rem; font-weight:600; letter-spacing:0.06em;">
                TRIPADVISOR REVIEWER ANALYTICS PLATFORM
            </div>
            <h1 style="margin:0.75rem 0 0.35rem 0; font-size:2.4rem; font-weight:800; color:#F8FAFC;">
                ReviewerGuard
            </h1>
            <p style="color:#94A3B8; font-size:1.02rem; max-width:640px; margin:0 auto;">
                Identifying Potential Outlier Reviewers on TripAdvisor Using
                <span style="color:#38BDF8;">Isolation Forest</span>,
                <span style="color:#38BDF8;">DBSCAN</span>, and
                <span style="color:#38BDF8;">Stacking Classifier</span>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_center, col_right = st.columns([1, 1.35, 1])
    with col_center:
        tab_signin, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_signin:
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter username (e.g., admin)")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In to Dashboard", use_container_width=True, type="primary")
                if submitted:
                    user = authenticate_user(username, password)
                    if user:
                        st.session_state["user"] = user
                        st.session_state["nav_page"] = "Dashboard"
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

            st.caption("Demo evaluator credentials: `admin` / `admin123`")
            if st.button("Quick Demo Sign In (admin)", use_container_width=True):
                user = authenticate_user("admin", "admin123")
                if user:
                    st.session_state["user"] = user
                    st.session_state["nav_page"] = "Dashboard"
                    st.rerun()

        with tab_register:
            with st.form("register_form"):
                new_name = st.text_input("Full Name", placeholder="e.g., Priya Sharma")
                new_user = st.text_input("Username", placeholder="Choose a username")
                new_pass = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                reg_submit = st.form_submit_button("Create Analyst Account", use_container_width=True)
                if reg_submit:
                    ok, msg = register_user(new_user, new_name, new_pass)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    st.markdown("<br>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown(
            """
            <div class="rg-card">
                <div class="rg-card-title">Unsupervised Detection</div>
                <p style="color:#94A3B8; font-size:0.88rem; margin:0;">
                    Isolation Forest & DBSCAN detect anomalous rating, frequency, and length patterns without requiring labels.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="rg-card">
                <div class="rg-card-title">Leak-Free Stacking Ensemble</div>
                <p style="color:#94A3B8; font-size:0.88rem; margin:0;">
                    Random Forest, SVM, and KNN combined via Logistic Regression meta-classifier with out-of-fold CV.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="rg-card">
                <div class="rg-card-title">Explainable Investigation</div>
                <p style="color:#94A3B8; font-size:0.88rem; margin:0;">
                    0–100 Behavioural Anomaly Score, plain-English flagging reasons, and downloadable CSV & PDF reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
