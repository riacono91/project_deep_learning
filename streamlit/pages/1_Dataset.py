# streamlit/pages/1_Dataset.py
# ------------------------------------------------------------
# "Dataset" page — story-like visualization with short text
# and three figures from: src/visualization/histogram_dataset_comparison/
# ------------------------------------------------------------

import streamlit as st
from pathlib import Path

# Try to use your shared styling helpers (optional, page works without them)
try:
    from ui_helpers import inject_css, section
    _HAS_UI_HELPERS = True
except Exception:
    _HAS_UI_HELPERS = False

# 1) Page config: sidebar label comes from this filename ("Dataset")
st.set_page_config(page_title="Dataset", page_icon="📊", layout="wide")

# 2) Optional CSS for your dark, X-ray theme
if _HAS_UI_HELPERS:
    inject_css()

# 3) Header
st.header("📊 Dataset")
st.caption("A quick, visual tour of the data we worked with.")

# 4) Resolve repo root from this file’s location:
#    .../streamlit/pages/1_Dataset.py → parents[2] is repo root
repo_root = Path(__file__).resolve().parents[2]

# 5) Folder that holds your PNGs
viz_dir = repo_root / "src" / "visualization" / "histogram_dataset_comparison"

# 6) The three images you want to show
img_original_split   = viz_dir / "first_dataset_categorized_second_dataset_lungSegmData.png"
img_merged_preproc   = viz_dir / "merged_dataset_used_for_preprocessing.png"
img_final_comparison = viz_dir / "final_comparison_all_datasets.png"

# 7) Story block #1 — lead + first figure (both inside a borderless img-card)
if _HAS_UI_HELPERS:
    section("Overview", "The raw data at a glance.")

if _HAS_UI_HELPERS:
    _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)

st.markdown('<p class="figure-lead"><b>55,000 X-ray images</b> divided into <b>three categories</b>: COVID, Non-COVID, Normal.</p>',
            unsafe_allow_html=True)
st.markdown('<p class="figure-lead">How the original datasets were divided (before any merging):</p>',
            unsafe_allow_html=True)

if img_original_split.exists():
    st.image(str(img_original_split), width="stretch")
else:
    st.error(f"Missing image: {img_original_split}")

if _HAS_UI_HELPERS:
    _ = st.markdown('</div>', unsafe_allow_html=True)

# 8) Story block #2 — lead + second figure
if _HAS_UI_HELPERS:
    section("Merging", "Bringing sources together for a single workflow.")

if _HAS_UI_HELPERS:
    _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)

st.markdown('<p class="figure-lead">We <b>merged the two datasets</b> to create a single, consistent input for preprocessing:</p>',
            unsafe_allow_html=True)

if img_merged_preproc.exists():
    st.image(str(img_merged_preproc), width="stretch")
else:
    st.error(f"Missing image: {img_merged_preproc}")

if _HAS_UI_HELPERS:
    _ = st.markdown('</div>', unsafe_allow_html=True)

# 9) Story block #3 — lead + third figure
if _HAS_UI_HELPERS:
    section("Final structure", "Unified categories across sources.")

if _HAS_UI_HELPERS:
    _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)

st.markdown('<p class="figure-lead">Final <b>unified structure</b>: first and second datasets combined into one dataset per category.</p>',
            unsafe_allow_html=True)

if img_final_comparison.exists():
    st.image(str(img_final_comparison), width="stretch")
else:
    st.error(f"Missing image: {img_final_comparison}")

if _HAS_UI_HELPERS:
    _ = st.markdown('</div>', unsafe_allow_html=True)
