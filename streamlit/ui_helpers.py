# streamlit/ui_helpers.py
from pathlib import Path
import streamlit as st

def inject_css() -> None:
    """Light CSS to make sections clean and consistent."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 4rem; }
        .card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(140, 149, 159, .2);
            border-radius: 16px;
            padding: 16px 18px;
            margin-bottom: 16px;
        }
        .section-title { font-weight: 700; font-size: 1.05rem; margin-bottom: .25rem; }
        .section-caption { color: rgba(60,60,60,.8); font-size: .9rem; margin-bottom: .75rem; }
        .ph {
            border: 2px dashed rgba(140,149,159,.5);
            border-radius: 14px; height: 320px;
            display: flex; align-items: center; justify-content: center;
            color: rgba(60,60,60,.8); background: rgba(246,248,250,.5);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def section(title: str, caption: str | None = None) -> None:
    """Consistent section header + optional caption."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)

def placeholder(label: str) -> None:
    """Dashed placeholder block with a label."""
    st.markdown(f'<div class="ph">{label}</div>', unsafe_allow_html=True)
