# streamlit/pages/1_Dataset.py
# ------------------------------------------------------------
# "Dataset Collection" page — how raw data was assembled
# ------------------------------------------------------------

import streamlit as st
from pathlib import Path

# Optional shared styling helpers
try:
    from ui_helpers import inject_css, section
    _HAS_UI_HELPERS = True
except Exception:
    _HAS_UI_HELPERS = False

# 1) Page config
st.set_page_config(page_title="Dataset Collection", page_icon="📦", layout="wide")
if _HAS_UI_HELPERS:
    inject_css()

# 2) Header
st.header("📦 Dataset Collection")
st.caption("How the data was assembled before preprocessing.")

# 3) Resolve repo root
repo_root = Path(__file__).resolve().parents[2]

# 4) Paths to figures
viz_dir = repo_root / "src" / "visualization" / "histogram_dataset_comparison"
img_total_all       = viz_dir / "total_images_all_datasets.png"
img_original_split  = viz_dir / "first_dataset_categorized_second_dataset_lungSegmData.png"
img_merged_preproc  = viz_dir / "merged_dataset_used_for_preprocessing.png"
img_final_compare   = viz_dir / "final_comparison_all_datasets.png"
flowchart_path      = repo_root / "reports" / "cov19_raw_data_structure_SR_20250920.png"

# 5) Overview + flowchart toggle
if _HAS_UI_HELPERS:
    section("Overview", "High-level view of our sources and assembly flow.")
else:
    st.subheader("Overview")

with st.container():
    st.markdown(
        """
        We started with two public datasets (Radiography + lung masks), then assembled a
        coherent dataset before any preprocessing. The steps below summarize this phase.
        """
    )
    show_flow = st.checkbox("Data Structure", value=False)
    if show_flow:
        if flowchart_path.exists():
            st.image(str(flowchart_path), use_container_width=True)
        else:
            st.error(f"Missing flowchart image: {flowchart_path}")

# 6) Raw data assembly steps (before preprocessing)
if _HAS_UI_HELPERS:
    section("Raw data assembly (before preprocessing)")
else:
    st.subheader("Raw data assembly (before preprocessing)")

st.markdown(
    """
1. **Download data**  
   - **COVID-19 Radiography Database** and **COVID-QU-Ex** (lung masks).

2. **Unsplitting COVID-QU-Ex**  
   - Recombine original *Train/Val/Test* into a **single tree** (keeps file organization simple).

3. **Recategorization of Radiography dataset**  
   - Merge original `Lung_Opacity` and `Viral Pneumonia` into **Non-COVID** → unified classes:  
     **COVID**, **Non-COVID**, **Normal**.

4. **Combine sets**  
   - Integrate **COVID-QU-Ex** (images + masks) into the recategorized Radiography set to create a
     **single working raw dataset** ready for preprocessing.
    """
)

# 7) Figures — tell the story in order
# 7a) Totals across sources (how big is everything?)
if _HAS_UI_HELPERS:
    section("We have 55,000 images after combining the 2 datasets")
st.markdown(
    '<p class="figure-lead">Total images across the two datasets before and after merging</p>',
    unsafe_allow_html=True,
)
if img_total_all.exists():
    st.image(str(img_total_all), use_container_width=True)
else:
    st.error(f"Missing image: {img_total_all}")

# 7b) Original category view + lung mask dataset
if _HAS_UI_HELPERS:
    section("Original Datasets")
st.markdown(
    '<p class="figure-lead">Dataset structure before and after recategorization</p>',
    unsafe_allow_html=True,
)
if img_original_split.exists():
    st.image(str(img_original_split), use_container_width=True)
else:
    st.error(f"Missing image: {img_original_split}")

# 7c) The merged working dataset used for preprocessing
if _HAS_UI_HELPERS:
    section("Merged Dataset")
st.markdown(
    '<p class="figure-lead">Dataset structure before and after merging</p>',
    unsafe_allow_html=True,
)
if img_merged_preproc.exists():
    st.image(str(img_merged_preproc), use_container_width=True)
else:
    st.error(f"Missing image: {img_merged_preproc}")

# 7d) Final comparison figure (sanity check on the unified structure)
if _HAS_UI_HELPERS:
    section("Datset Structure")
st.markdown(
    '<p class="figure-lead">Final structure before and after merging</p>',
    unsafe_allow_html=True,
)
if img_final_compare.exists():
    st.image(str(img_final_compare), use_container_width=True)
else:
    st.error(f"Missing image: {img_final_compare}")


