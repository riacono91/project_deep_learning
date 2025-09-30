# streamlit/ui_helpers.py
# Shared UI utilities: CSS + section titles + (optional) placeholder.

from pathlib import Path
import streamlit as st

def inject_css() -> None:
    """Light CSS tuned for an X-ray / dark UI."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 2rem; padding-bottom: 3rem; }

        /* Card (keep for general sections) */
        .card {
            background: rgba(17, 24, 39, 0.75);
            border: 1px solid rgba(103, 232, 249, 0.08);
            border-radius: 16px;
            padding: 16px 18px;
            margin-bottom: 16px;
            box-shadow: 0 1px 12px rgba(0,0,0,0.25);
        }

        /* Borderless, clean container for figure + lead text */
        .img-card {
            background: transparent;
            border: 0;
            border-radius: 0;
            padding: 0;
            margin: 0 0 18px 0;
        }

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

        /* Big hero container (Overview page) */
        .hero { border-radius: 14px; overflow: hidden;
                border: 1px solid rgba(103, 232, 249, 0.12); }
        .stImage { margin: 0; }

        /* Lead line above figures */
        .figure-lead {
            margin: 0 0 8px 0;
            font-weight: 600;
            color: #e5f0f7;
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
