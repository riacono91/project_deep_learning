# streamlit/ui_helpers.py
# Shared UI utilities: CSS + section titles + (optional) placeholder.

from pathlib import Path
import streamlit as st

def inject_css() -> None:
    """Light CSS tuned for an X-ray / dark UI."""
    st.markdown(
        """
        <style>
        /* Space the main container a bit */
        .block-container { padding-top: 2rem; padding-bottom: 3rem; }

        /* Cards: subtle glass on dark background */
        .card {
            background: rgba(17, 24, 39, 0.75);           /* translucent slate */
            border: 1px solid rgba(103, 232, 249, 0.08);  /* faint cyan border */
            border-radius: 16px;
            padding: 16px 18px;
            margin-bottom: 16px;
            box-shadow: 0 1px 12px rgba(0,0,0,0.25);
        }

        /* Section headers */
        .section-title {
            font-weight: 700;
            font-size: 1.05rem;
            letter-spacing: 0.2px;
            margin-bottom: .25rem;
            color: #e5f0f7;
        }
        .section-caption {
            color: rgba(229, 240, 247, .7);
            font-size: .9rem;
            margin-bottom: .75rem;
        }

        /* Big hero image container (edge-to-edge inside its column) */
        .hero {
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid rgba(103, 232, 249, 0.12);
        }
        /* Remove default image margins; keep no caption */
        .stImage { margin: 0; }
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
    """Dashed placeholder block (unused on overview, kept for later pages)."""
    st.markdown(
        """
        <div style="
            border: 2px dashed rgba(103, 232, 249, .35);
            border-radius: 14px; height: 300px;
            display:flex;align-items:center;justify-content:center;
            color: rgba(229,240,247,.75);
        ">{}</div>
        """.format(label),
        unsafe_allow_html=True,
    )
