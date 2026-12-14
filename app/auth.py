"""Email/password and native Streamlit Google authentication."""

import hashlib
import hmac
import re
import secrets
import sqlite3

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

import db
import ui


PBKDF2_ITERATIONS = 310_000
EMAIL_PATTERN = re.compile(r"^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}$", re.IGNORECASE)


def google_is_configured():
    try:
        auth_config = st.secrets.get("auth", {})
    except StreamlitSecretNotFoundError:
        return False
    provider = auth_config.get("google", {})
    return all(auth_config.get(key) for key in ("redirect_uri", "cookie_secret")) and all(
        provider.get(key) for key in ("client_id", "client_secret", "server_metadata_url")
    )


def password_digest(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)


def validate_email(email):
    return bool(EMAIL_PATTERN.fullmatch(email.strip()))


def create_account(name, email, password, confirm):
    name = name.strip()
    email = email.strip().lower()
    if not name:
        return None, "Enter your name to create an account."
    if not validate_email(email):
        return None, "Enter a valid email address."
    if len(password) < 8:
        return None, "Your password must be at least 8 characters."
    if password != confirm:
        return None, "Those passwords do not match."
    if db.find_user(email):
        return None, "An account with that email already exists. Try signing in."
    salt = secrets.token_bytes(16)
    try:
        user_id = db.create_user(email, name, salt, password_digest(password, salt))
    except sqlite3.IntegrityError:
        return None, "An account with that email already exists. Try signing in."
    return {"id": user_id, "key": email, "email": email, "name": name, "provider": "email"}, None


def sign_in(email, password):
    email = email.strip().lower()
    if not validate_email(email):
        return None, "Enter a valid email address."
    user = db.find_user(email)
    if not user or user["salt"] is None or user["password_hash"] is None:
        return None, "Email or password is incorrect."
    if not hmac.compare_digest(password_digest(password, user["salt"]), user["password_hash"]):
        return None, "Email or password is incorrect."
    return {"id": user["id"], "key": user["email"], "email": user["email"],
            "name": user["name"], "provider": "email"}, None


def google_user():
    if not getattr(st.user, "is_logged_in", False):
        return None
    email = getattr(st.user, "email", None)
    if not email:
        return None
    name = getattr(st.user, "name", None) or email.split("@", 1)[0]
    return db.get_or_create_oauth_user(email.strip().lower(), name)


def continue_as_guest():
    guest_key = st.session_state.get("guest_key")
    if not guest_key:
        guest_key = "guest:" + secrets.token_urlsafe(16)
        st.session_state["guest_key"] = guest_key
    return {"id": None, "key": guest_key, "email": "", "name": "Guest", "provider": "guest"}


def render_auth_page():
    left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
    with left:
        ui.html("""
        <div class="auth-brand-panel">
          <div class="auth-brand"><span class="auth-logo">⌂</span> Zameen Analyzer</div>
          <div class="eyebrow">A clearer view of property value</div>
          <h1>Make your next move with confidence.</h1>
          <p>One calm place to understand home prices, compare neighbourhoods, and keep your estimates close.</p>
          <div class="auth-trust">Local account · Private prediction history · No property data leaves your browser</div>
        </div>
        """)
    with right:
        with st.container(key="auth_card", border=True):
            ui.html('<div class="auth-card-title">Welcome to Zameen</div><div class="section-sub">Sign in or create a free account to continue.</div>')
            sign_in_tab, sign_up_tab = st.tabs(["Sign in", "Sign up"])
            with sign_in_tab:
                with st.form("sign_in_form"):
                    email = st.text_input("Email", placeholder="you@example.com", key="signin_email")
                    password = st.text_input("Password", type="password", key="signin_password")
                    submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
                if submitted:
                    user, error = sign_in(email, password)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = user
                        st.session_state["route"] = "dashboard"
                        st.rerun()
            with sign_up_tab:
                with st.form("sign_up_form"):
                    name = st.text_input("Full name", placeholder="Your name", key="signup_name")
                    email = st.text_input("Email", placeholder="you@example.com", key="signup_email")
                    password = st.text_input("Password", type="password", help="At least 8 characters",
                                             key="signup_password")
                    confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
                    submitted = st.form_submit_button("Create account", type="primary", width="stretch")
                if submitted:
                    user, error = create_account(name, email, password, confirm)
                    if error:
                        st.error(error)
                    else:
                        st.session_state["user"] = user
                        st.session_state["route"] = "dashboard"
                        st.rerun()
            configured = google_is_configured()
            if configured:
                if st.button("Continue with Google", width="stretch", key="google_login"):
                    st.login("google")
            else:
                st.button("Continue with Google", disabled=True, width="stretch", key="google_login_disabled")
                st.caption("Google sign-in is unavailable until OAuth is configured in .streamlit/secrets.toml.")
            if st.button("Continue as Guest", width="stretch", key="guest_login"):
                st.session_state["user"] = continue_as_guest()
                st.session_state["route"] = "dashboard"
                st.rerun()
            if st.button("← Back to home", key="auth_home"):
                st.session_state["route"] = "landing"
                st.rerun()
