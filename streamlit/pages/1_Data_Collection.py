# streamlit/pages/1_Dataset.py

# ==========================
# "Dataset Collection" page
# ==========================

import streamlit as st
from pathlib import Path

# Optional shared styling helpers
try:
    from ui_helpers import inject_css, section
    _HAS_UI_HELPERS = True
except Exception:
    _HAS_UI_HELPERS = False

#----------------
# 1) Page config
#----------------
st.set_page_config(page_title="Dataset Collection", page_icon="📦", layout="wide")
if _HAS_UI_HELPERS:
    inject_css()

st.markdown("""
<style>
  .main .block-container { max-width: 1100px; padding-top: 0.6rem; padding-bottom: 1.2rem; }
  .stImage img { max-height: 620px; object-fit: contain; }
  .spacer { height: 0.6rem; }
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

def show_centered_image(path: Path, caption: str | None = None, px: int = 900):
    if path.exists():
        left, mid, right = st.columns([1, 3, 1])
        with mid:
            st.image(str(path), caption=caption, width=px)
    else:
        st.error(f"Missing image: {path}")

#-----------
# 2) Header
#-----------
st.header("📦 Data Collection")
st.caption("How the data was assembled before preprocessing.")
spacer()

#---------------------
# 3) Resolve repo root
#---------------------
repo_root = Path(__file__).resolve().parents[2]

#--------------------
# 4) Paths to figures
#--------------------
viz_dir = repo_root / "src" / "visualization" / "histogram_dataset_comparison"
img1_totals         = viz_dir / "total_images_all_datasets.png"
img2_original_split = viz_dir / "first_dataset_categorized_second_dataset_lungSegmData.png"
img3_merged_preproc = viz_dir / "merged_dataset_used_for_preprocessing.png"
img4_final_compare  = viz_dir / "final_comparison_all_datasets.png"
flowchart_path      = repo_root / "reports" / "figures_data_preparation" / "cov19_raw_data_structure_SR_20250920.png"

#-------------------------------
# 5) Overview + flowchart toggle
#-------------------------------
if _HAS_UI_HELPERS:
    section("Overview", "High-level view of our sources and assembly flow.")
else:
    st.subheader("Overview")

st.markdown(
    "We started with two public datasets (Radiography + lung masks) and assembled a "
    "coherent dataset before any preprocessing."
)

if st.checkbox("Data structure flowchart", value=False):
    show_centered_image(flowchart_path, px=900)
spacer()

#--------------------------------------------------
# 6) Raw data assembly steps (before preprocessing)
#--------------------------------------------------
if _HAS_UI_HELPERS:
    section("Raw data assembly (before preprocessing)")
else:
    st.subheader("Raw data assembly (before preprocessing)")

st.markdown(
    """
1. **Download data**  
   - **COVID-19 Radiography Database** and **COVID-QU-Ex** (lung masks).
"""
)
spacer()

st.markdown(
    """
2. **Unsplitting COVID-QU-Ex**  
   – Recombine original *Train/Val/Test* into a **single tree** (simpler organization).
    """
)
spacer()

st.markdown(
    """
3. **Recategorization of Radiography dataset**  
   – Merge `Lung_Opacity` and `Viral Pneumonia` into **Non-COVID** → unified classes:  
     **COVID**, **Non-COVID**, **Normal**.
    """
)
if st.checkbox("Oiginal datasets view (before merge/after recategorization)", value=False):
    show_centered_image(img2_original_split, px=900)
spacer()

st.markdown(
    """
4. **Combine sets**  
   – Integrate **COVID-QU-Ex** (images + masks) into the recategorized Radiography set to create a
     **single working raw dataset** ready for preprocessing.
    """
)
if st.checkbox("Merged working dataset used for preprocessing", value=False):
    show_centered_image(img3_merged_preproc, px=900)
spacer()

#image 4 here (totals)
if st.checkbox("Final unified structure / class balance", value=False):
    show_centered_image(img4_final_compare, px=900)
spacer()

if st.checkbox("Total images across sources (before/after merging)", value=False):
    show_centered_image(img1_totals, px=900)

