"""Shared presentation helpers for the Streamlit pages."""

from pathlib import Path
import streamlit as st


def html(markup):
    clean = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def load_css():
    css_path = Path(__file__).resolve().parent / "style.css"
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def logo():
    return """
    <span class="brand-mark" aria-hidden="true">
      <svg viewBox="0 0 40 40" role="img">
        <path d="M5 18.5 20 6l15 12.5v15a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2z"
          fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M15 35V22h10v13M12 17l8-6 8 6" fill="none" stroke="currentColor"
          stroke-width="2.6" stroke-linejoin="round"/>
      </svg>
    </span>
    """
