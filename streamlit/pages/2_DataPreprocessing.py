# streamlit/pages/2_DataPreprocessing.py
# ------------------------------------------------------------
# "Data preprocessing" page — mirrors your structure and
# shows your brightness/contrast figures in a clean, story-like flow.
# It references your existing PNGs in:
#   src/visualization/histogram_comparison_brightness_and_contrast/
#   src/visualization/xray_images_comparison_brightness_and_contrast/
# ------------------------------------------------------------

import streamlit as st
from pathlib import Path

# Try to reuse your shared styling utilities (CSS + section headers).
# The page works even if ui_helpers isn't present.
try:
    from ui_helpers import inject_css, section
    _HAS_UI_HELPERS = True
except Exception:
    _HAS_UI_HELPERS = False

# 1) Page config: sidebar label comes from filename ("DataPreprocessing")
st.set_page_config(page_title="Data preprocessing", page_icon="🧼", layout="wide")

# 2) Optional CSS (dark X-ray theme with borderless .img-card)
if _HAS_UI_HELPERS:
    inject_css()

# 3) Header
st.header("🧼 Data preprocessing")
st.caption("What we do to prepare the X-rays before modeling.")

# 4) Resolve repo root:
#    this file → .../streamlit/pages/2_DataPreprocessing.py
#    parents[2] → repo root
repo_root = Path(__file__).resolve().parents[2]

# 5) Source folders for your figures
viz_bc_dir   = repo_root / "src" / "visualization" / "histogram_comparison_brightness_and_contrast"
viz_xray_dir = repo_root / "src" / "visualization" / "xray_images_comparison_brightness_and_contrast"

# 6) Figure paths you provided
img_bright_hist_adj = viz_bc_dir / "brightness_after_histogram_adjustment_with_summary.png"
img_bright_maskcrop = viz_bc_dir / "brightness_maskcropped_with_summary.png"
img_bright_norm     = viz_bc_dir / "brightness_normalized_with_summary.png"

img_contrast_hist_adj = viz_bc_dir / "contrast_after_histogram_adjustment_with_summary.png"
img_contrast_maskcrop = viz_bc_dir / "contrast_maskcropped_with_summary.png"
img_contrast_norm     = viz_bc_dir / "contrast_normalized_with_summary.png"

img_sample_maskcrop = viz_xray_dir / "sample_before_after_maskcropped.png"

# 7) Helper to render a single-figure block with a lead sentence, without borders
def show_figure(lead_text: str, image_path: Path) -> None:
    """Show a one-line lead and a single image inside a borderless wrapper."""
    if _HAS_UI_HELPERS:
        _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)  # assign to '_' so Streamlit doesn't render the return value
    # Lead line right above the figure
    st.markdown(f'<p class="figure-lead">{lead_text}</p>', unsafe_allow_html=True)

    # Image (full column width)
    if image_path.exists():
        st.image(str(image_path), width="stretch")
    else:
        st.error(f"Missing image: {image_path}")

    if _HAS_UI_HELPERS:
        _ = st.markdown('</div>', unsafe_allow_html=True)

# 8) Helper to render a two-figure comparison row (e.g., brightness vs contrast)
def show_two_figures(lead_text: str, left_img: Path, right_img: Path, left_label: str = "", right_label: str = "") -> None:
    """Show a lead line + two images side-by-side (e.g., brightness & contrast)."""
    if _HAS_UI_HELPERS:
        _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)
    st.markdown(f'<p class="figure-lead">{lead_text}</p>', unsafe_allow_html=True)

    cols = st.columns(2)
    with cols[0]:
        if left_label:
            st.caption(left_label)
        if left_img.exists():
            st.image(str(left_img), width="stretch")
        else:
            st.error(f"Missing image: {left_img}")
    with cols[1]:
        if right_label:
            st.caption(right_label)
        if right_img.exists():
            st.image(str(right_img), width="stretch")
        else:
            st.error(f"Missing image: {right_img}")

    if _HAS_UI_HELPERS:
        _ = st.markdown('</div>', unsafe_allow_html=True)

# ------------------------------------------------------------
# STRUCTURE YOU REQUESTED (mapped to main_cov19 switches)
# ------------------------------------------------------------

# A) Overview of steps (short bullets)
if _HAS_UI_HELPERS:
    section("Steps", "What we do before modeling.")
st.markdown(
    """
- **Remove duplicates and outliers**  *(script: `check_duplicates1` ✓; outlier checks via EDA notebooks)*  
- **Resize to 256×256**  *(script: `resize_resolution` ✓)*  
- **Mask cropping**  *(script: `crop_masks` ✓)*  
- **Normalization (0→1)** — **Step 6**  *(script: `normalize_pics` ✓)*  
- **Histogram adjustment** — align brightness & contrast  *(script: `balance_brightness`)*  
- **Optional flattening** — for MLP / classical baselines  *(post-preprocessing step)*  
- **Save as `.npy`**:  
  - 2D matrices **after Step 6** → CNN / transfer learning  
  - Flattened vectors **after flattening** → classical models  
"""
)

# B) (Optional) processing flow picture — drop a PNG at artifacts/curves/preprocessing_flow.png
flow_candidates = [
    repo_root / "artifacts" / "curves" / "preprocessing_flow.png",           # preferred
    repo_root / "artifacts" / "curves" / "overview_preprocessing.png",       # alt name
]
flow_img = next((p for p in flow_candidates if p.exists()), None)
if flow_img:
    if _HAS_UI_HELPERS:
        section("Pipeline flow", "At a glance.")
    show_figure("Preprocessing flow we follow before modeling:", flow_img)

# C) Remove duplicates & outliers — explanatory text (no figure provided here)
if _HAS_UI_HELPERS:
    section("Remove duplicates & outliers", "Quality & consistency checks.")
st.markdown(
    """
- We remove **duplicate masks/images** to avoid label leakage or repeated samples.  
- **Outlier scans** (EDA) flag unusual brightness/contrast for manual review.  
"""
)

# D) Resize — explanatory text (no explicit figure provided)
if _HAS_UI_HELPERS:
    section("Resize to 256×256", "Standardizing inputs for batching and models.")
st.markdown(
    """
- All images are resized to **256×256** to harmonize dimensions and speed up training.  
"""
)

# E) Mask cropping — show sample before/after, plus brightness/contrast after cropping
if _HAS_UI_HELPERS:
    section("Mask cropping", "Focus on the lung area using provided masks.")

# Sample before/after (single figure)
show_figure(
    "Example: **before vs after** mask cropping on a single image:",
    img_sample_maskcrop
)

# Brightness/contrast after mask cropping (two figures)
show_two_figures(
    "Distribution after **mask cropping**:",
    left_img=img_bright_maskcrop, right_img=img_contrast_maskcrop,
    left_label="Brightness (cropped)", right_label="Contrast (cropped)"
)

# F) Normalization — brightness/contrast after normalization
if _HAS_UI_HELPERS:
    section("Normalization (0→1) — Step 6", "Scale pixel intensities to a common range.")
st.markdown(
    """
- Pixels scaled to **[0, 1]** → stabilizes training and helps generalization.  
"""
)
show_two_figures(
    "Distribution after **normalization (Step 6)**:",
    left_img=img_bright_norm, right_img=img_contrast_norm,
    left_label="Brightness (normalized)", right_label="Contrast (normalized)"
)

# G) Histogram adjustment — brightness/contrast after alignment
if _HAS_UI_HELPERS:
    section("Histogram adjustment", "Align brightness/contrast across images.")
st.markdown(
    """
- Adjust global brightness/contrast to **reduce acquisition variance** across sources.  
"""
)
show_two_figures(
    "Distribution after **histogram adjustment**:",
    left_img=img_bright_hist_adj, right_img=img_contrast_hist_adj,
    left_label="Brightness (adjusted)", right_label="Contrast (adjusted)"
)

# H) Optional flattening & `.npy` outputs — explanatory text
if _HAS_UI_HELPERS:
    section("Outputs for modeling", "What we save for downstream models.")
st.markdown(
    """
- Save **2D arrays** *(post-normalization)* as `.npy` for **CNN/transfer learning**.  
- Optionally **flatten** images *(post-preprocessing)* to 1D vectors for **MLP / classical** baselines.  
"""
)
