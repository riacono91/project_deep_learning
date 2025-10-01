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

# 7) Helper to render a single-figure block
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
def show_two_figures(lead_html: str, left_img: Path, right_img: Path,
                     left_label: str = "", right_label: str = "") -> None:
    """Show a lead line + two images side-by-side (e.g., brightness & contrast)."""
    if _HAS_UI_HELPERS:
        _ = st.markdown('<div class="img-card">', unsafe_allow_html=True)
    st.markdown(f'<p class="figure-lead">{lead_html}</p>', unsafe_allow_html=True)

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
# NUMBERED STEPS (with images where available)
# ------------------------------------------------------------

# Step 1 — Remove duplicates & outliers
if _HAS_UI_HELPERS:
    section("Step 1 — Remove duplicates & outliers", "Quality & consistency checks.")
else:
    st.subheader("Step 1 — Remove duplicates & outliers")
st.markdown(
    """
- Remove **duplicate masks/images** to prevent leakage and bias *(script: `check_duplicates1`)*.  
- **Outlier scans** (from EDA) flag unusual brightness/contrast for manual review.  
"""
)

# Step 2 — Resize to 256×256
if _HAS_UI_HELPERS:
    section("Step 2 — Resize to 256×256", "Standardized inputs.")
else:
    st.subheader("Step 2 — Resize to 256×256")
st.markdown(
    """
- Resize all images to **256×256** for consistent batching and faster training *(script: `resize_resolution`)*.  
"""
)

# Step 3 — Mask cropping (with before/after example + distributions)
if _HAS_UI_HELPERS:
    section("Step 3 — Mask cropping", "Focus on lung fields using masks.")
else:
    st.subheader("Step 3 — Mask cropping")

show_figure(
    "Example: <b>before vs after</b> applying the lung mask to crop the image:",
    img_sample_maskcrop
)
show_two_figures(
    "After <b>mask cropping</b>, distribution snapshots:",
    left_img=img_bright_maskcrop, right_img=img_contrast_maskcrop,
    left_label="Brightness (cropped)", right_label="Contrast (cropped)"
)

# Step 4 — Normalization (0→1) — Step 6
if _HAS_UI_HELPERS:
    section("Step 4 — Normalization (0→1) — Step 6", "Scale intensities to a common range.")
else:
    st.subheader("Step 4 — Normalization (0→1) — Step 6")

st.markdown(
    """
- Scale pixels to **[0, 1]** to stabilize optimization *(script: `normalize_pics`)*.  
"""
)
show_two_figures(
    "After <b>normalization</b>, distribution snapshots:",
    left_img=img_bright_norm, right_img=img_contrast_norm,
    left_label="Brightness (normalized)", right_label="Contrast (normalized)"
)

# Step 5 — Histogram adjustment
if _HAS_UI_HELPERS:
    section("Step 5 — Histogram adjustment", "Align brightness/contrast across sources.")
else:
    st.subheader("Step 5 — Histogram adjustment")

st.markdown(
    """
- Reduce acquisition variance by aligning global brightness/contrast *(script: `balance_brightness`)*.  
"""
)
show_two_figures(
    "After <b>histogram adjustment</b>, distribution snapshots:",
    left_img=img_bright_hist_adj, right_img=img_contrast_hist_adj,
    left_label="Brightness (adjusted)", right_label="Contrast (adjusted)"
)

# Step 6 — Optional flattening
if _HAS_UI_HELPERS:
    section("Step 6 — Optional flattening", "Inputs for classical/MLP baselines.")
else:
    st.subheader("Step 6 — Optional flattening")

st.markdown(
    """
- Optionally **flatten** 2D arrays to **1D vectors** for MLP or classical models *(post-preprocessing step)*.  
"""
)

# Step 7 — Save processed data as .npy
if _HAS_UI_HELPERS:
    section("Step 7 — Save processed data as `.npy`", "Outputs consumed by modeling.")
else:
    st.subheader("Step 7 — Save processed data as `.npy`")

st.markdown(
    """
- **2D matrices** *(after Step 4/5/6, typically post-normalization)* → for **CNN / transfer learning**.  
- **Flattened vectors** *(after Step 6)* → for **classical models / MLP baselines**.  
"""
)



