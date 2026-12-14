"""Streamlit entry point and session-state router."""

import html
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import auth
import dashboard
import db
import landing
import ui


st.set_page_config(
    page_title="Zameen House Price Analyzer",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="auto",
)

db.initialize()
ui.load_css()
st.session_state.setdefault("route", "landing")
st.session_state.setdefault("selected_page", "Dashboard")

oauth_user = auth.google_user()
if oauth_user:
    st.session_state["user"] = oauth_user
    if st.session_state["route"] == "auth":
        st.session_state["route"] = "dashboard"

route = st.session_state["route"]
if route == "landing":
    landing.render()
elif route == "auth":
    auth.render_auth_page()
else:
    user = st.session_state.get("user")
    if not user:
        st.session_state["route"] = "auth"
        st.rerun()

    data = dashboard.load_dashboard_data()
    pages = ["Dashboard", "Price Predictor", "Market Explorer", "Area Clusters",
             "Model Report", "My History", "About"]
    icons = {
        "Dashboard": "dashboard",
        "Price Predictor": "query_stats",
        "Market Explorer": "travel_explore",
        "Area Clusters": "bubble_chart",
        "Model Report": "analytics",
        "My History": "history",
        "About": "info",
    }

    with st.sidebar:
        ui.html(f'<div class="sidebar-brand">{ui.logo()}<span>Zameen<span> Analyzer</span></span></div>')
        if st.button(":material/auto_awesome:  3D Title Page", key="nav_project_showcase",
                     width="stretch"):
            st.session_state["route"] = "landing"
            st.rerun()
        st.markdown('<div class="sidebar-caption">WORKSPACE</div>', unsafe_allow_html=True)
        for page in pages:
            is_active = st.session_state["selected_page"] == page
            if st.button(
                f":material/{icons[page]}:  {page}",
                key=f"nav_{page}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["selected_page"] = page
                st.rerun()
        st.markdown('<div class="sidebar-spacer"></div>', unsafe_allow_html=True)
        name = html.escape(user.get("name") or "Guest")
        email = html.escape(user.get("email") or "Guest session")
        initials = html.escape("".join(part[0] for part in name.split()[:2]).upper() or "G")
        ui.html(f'<div class="sidebar-user"><span class="avatar">{initials}</span>'
                f'<span><b>{name}</b><small>{email}</small></span></div>')
        if st.button("Log out", key="logout", width="stretch"):
            is_google = user.get("provider") == "google" and getattr(st.user, "is_logged_in", False)
            for key in ["user", "result", "quick_prefill", "guest_key"]:
                st.session_state.pop(key, None)
            st.session_state["selected_page"] = "Dashboard"
            st.session_state["route"] = "landing"
            if is_google:
                st.logout()
            st.rerun()

    current_page = st.session_state["selected_page"]
    heading, greeting = st.columns([1.2, 1], vertical_alignment="center")
    with heading:
        st.markdown(f'<div class="top-page-title">{html.escape(current_page)}</div>',
                    unsafe_allow_html=True)
    with greeting:
        st.markdown(f'<div class="top-greeting">Welcome back, <b>{html.escape(user.get("name") or "there")}</b></div>',
                    unsafe_allow_html=True)

    if current_page in {"Dashboard", "Price Predictor", "Market Explorer", "Area Clusters"}:
        if not data["metrics"] or data["listings"].empty:
            st.info("Processed project data is missing. From the project folder run `python src/run_pipeline.py`.")
        if current_page == "Price Predictor" and (not data["metrics"] or data["model"] is None):
            st.warning("The saved model or metrics are unavailable, so predictions are disabled.")
        else:
            dashboard.render_page(current_page, data, user)
    else:
        dashboard.render_page(current_page, data, user)
