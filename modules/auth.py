"""
Module: auth.py
Purpose: Handle user authentication – signup, login, session management.
Credentials are persisted in a local CSV file.
"""

import os
import hashlib
import pandas as pd
import streamlit as st

# Path to the users CSV file
USERS_CSV = "data/users.csv"
COLUMNS   = ["username", "email", "password_hash"]


# ─────────────────────────────────────────────────────────────────────────────
# Internal Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _hash_password(password: str) -> str:
    """Return the SHA-256 hex digest of the password."""
    return hashlib.sha256(password.encode()).hexdigest()


def _load_users() -> pd.DataFrame:
    """Load users from CSV, creating the file if it does not exist."""
    os.makedirs(os.path.dirname(USERS_CSV), exist_ok=True)
    if os.path.exists(USERS_CSV):
        df = pd.read_csv(USERS_CSV)
        # Ensure all expected columns are present
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df
    return pd.DataFrame(columns=COLUMNS)


def _save_users(df: pd.DataFrame) -> None:
    """Persist the users DataFrame to CSV."""
    os.makedirs(os.path.dirname(USERS_CSV), exist_ok=True)
    df.to_csv(USERS_CSV, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def signup_user(username: str, email: str, password: str) -> tuple[bool, str]:
    """
    Register a new user.

    Returns
    -------
    (True, "success message") or (False, "error message")
    """
    df = _load_users()

    if username.strip() == "" or email.strip() == "" or password.strip() == "":
        return False, "All fields are required."

    if username in df["username"].values:
        return False, "Username already exists. Please choose a different one."

    if email in df["email"].values:
        return False, "An account with this email already exists."

    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    new_row = pd.DataFrame([{
        "username"     : username,
        "email"        : email,
        "password_hash": _hash_password(password),
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    _save_users(df)
    return True, f"Account created successfully! Welcome, {username} 🌱"


def login_user(username: str, password: str) -> tuple[bool, str]:
    """
    Verify login credentials.

    Returns
    -------
    (True, "success message") or (False, "error message")
    """
    df = _load_users()

    if username.strip() == "" or password.strip() == "":
        return False, "Please enter both username and password."

    user_rows = df[df["username"] == username]
    if user_rows.empty:
        return False, "Username not found. Please sign up first."

    stored_hash = user_rows.iloc[0]["password_hash"]
    if stored_hash != _hash_password(password):
        return False, "Incorrect password. Please try again."

    return True, f"Welcome back, {username}! 🌿"


def get_user_info(username: str) -> dict:
    """Return a dict of user info for the given username."""
    df = _load_users()
    rows = df[df["username"] == username]
    if rows.empty:
        return {}
    row = rows.iloc[0]
    return {"username": row["username"], "email": row["email"]}


# ─────────────────────────────────────────────────────────────────────────────
# Streamlit Authentication UI
# ─────────────────────────────────────────────────────────────────────────────

def show_auth_page() -> None:
    """
    Render the combined Login / Signup page.
    Sets st.session_state.logged_in and st.session_state.username on success.
    """
    st.markdown("## 🌾 AgriVision AI — Authentication")
    st.markdown("---")

    tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign Up"])

    # ── LOGIN TAB ────────────────────────────────────────────────────────────
    with tab_login:
        st.subheader("Login to your account")
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")

        if st.button("Login", use_container_width=True, key="btn_login"):
            success, msg = login_user(username, password)
            if success:
                st.success(msg)
                st.session_state.logged_in  = True
                st.session_state.username   = username
                st.rerun()
            else:
                st.error(msg)

    # ── SIGNUP TAB ───────────────────────────────────────────────────────────
    with tab_signup:
        st.subheader("Create a new account")
        new_username = st.text_input("Choose a Username", key="signup_username")
        new_email    = st.text_input("Email Address",     key="signup_email")
        new_password = st.text_input("Password (min 6 chars)", type="password", key="signup_password")
        confirm_pass = st.text_input("Confirm Password",  type="password", key="signup_confirm")

        if st.button("Sign Up", use_container_width=True, key="btn_signup"):
            if new_password != confirm_pass:
                st.error("Passwords do not match.")
            else:
                success, msg = signup_user(new_username, new_email, new_password)
                if success:
                    st.success(msg)
                    st.info("Please switch to the Login tab to sign in.")
                else:
                    st.error(msg)
