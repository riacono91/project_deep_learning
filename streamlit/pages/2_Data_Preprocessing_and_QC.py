# streamlit/pages/2_Data_Preprocessing_and_QC.py
# ------------------------------------------------------------
# "Data preprocessing & QC" — mirrors main_cov19.py steps
# ------------------------------------------------------------

import streamlit as st
from pathlib import Path

# Optional shared styling helpers
try:
    from ui_helpers import inject_css, section
    _HAS_UI_HELPERS = True
except Exception:
    _HAS_UI_HELPERS = False

# ---- Page config
st.set_page_config(page_title="Data preprocessing & QC", page_icon="🧼", layout="wide")
if _HAS_UI_HELPERS:
    inject_css()

st.markdown("""
<style>
  .main .block-container {
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }
  /* keep huge/tall images sane */
  .stImage img { max-height: 680px; object-fit: contain; }
</style>
""", unsafe_allow_html=True)

# ---- Header
st.header("🧼 Data preprocessing & Quality Control")
st.caption("")

# ---- Repo root
repo_root = Path(__file__).resolve().parents[2]

# ---- Figure roots
viz_bc_dir     = repo_root / "src" / "visualization" / "histogram_comparison_brightness_and_contrast"
viz_xray_dir   = repo_root / "src" / "visualization" / "xray_images_comparison_brightness_and_contrast"
viz_outliers   = repo_root / "src" / "visualization" / "outliers_graphs"

# ---- Figures
# Mask cropping example
img_sample_maskcrop = viz_xray_dir / "sample_before_after_maskcropped.png"

# Brightness/Contrast snapshots at key stages
img_bright_maskcrop = viz_bc_dir / "brightness_maskcropped_with_summary.png"
img_contrast_maskcrop = viz_bc_dir / "contrast_maskcropped_with_summary.png"

img_bright_norm = viz_bc_dir / "brightness_normalized_with_summary.png"
img_contrast_norm = viz_bc_dir / "contrast_normalized_with_summary.png"

img_bright_hist_adj = viz_bc_dir / "brightness_after_histogram_adjustment_with_summary.png"
img_contrast_hist_adj = viz_bc_dir / "contrast_after_histogram_adjustment_with_summary.png"

# Outlier examples (inline) + optional diagnostics (checkbox)
img_outlier_examples_b = viz_outliers / "outlier_examples_brightness.png"
img_outlier_examples_c = viz_outliers / "outlier_examples_contrast.png"
diag_b_hist   = viz_outliers / "brightness_outliers_hist.png"
diag_b_scatt  = viz_outliers / "brightness_outliers_scatter.png"
diag_b_pair   = viz_outliers / "brightness_outliers_scatter_side_by_side.png"
diag_c_hist   = viz_outliers / "contrast_outliers_hist.png"
diag_c_scatt  = viz_outliers / "contrast_outliers_scatter.png"
diag_c_pair   = viz_outliers / "contrast_outliers_scatter_side_by_side.png"

# ---- Small helpers
def lead(text: str):
    st.markdown(f'<p class="figure-lead">{text}</p>', unsafe_allow_html=True)

def show_img(path: Path, caption: str | None = None):
    if path.exists():
        st.image(str(path), use_container_width=True, caption=caption)
    else:
        st.error(f"Missing image: {path}")

def two_cols(img_l: Path, img_r: Path, cap_l: str = "", cap_r: str = ""):
    c1, c2 = st.columns(2)
    with c1:
        show_img(img_l, cap_l if cap_l else None)
    with c2:
        show_img(img_r, cap_r if cap_r else None)

# ============================================================
# STEPS
# ============================================================

# STEP 0 — Basic checks
if _HAS_UI_HELPERS:
    section("Step 0 — Basic first checks before QC")
else:
    st.subheader("Step 0 — Basic integrity checks")

st.markdown(
    """
- **Mask checks:** each X-ray must have a mask; masks should be **binary (black/white)** only.  
- **Metadata checks:** filenames are present across images, masks, and metadata sheets.  
    """
)

# STEP 1 — Remove duplicates (within & across categories)
if _HAS_UI_HELPERS:
    section("Step 1 — Removing duplicates", "Cross-checking duplicates in all categories to avoid data leakage.")
else:
    st.subheader("Step 1 — Remove duplicates")

#st.markdown(
#    """
#- Remove exact duplicates **inside each category** *and* **cross-category** to prevent **data leakage** and contradictory labels.
#    """
#)

#--------------------------------------------------
# STEP 2 — Outlier screening (brightness & contrast)
#--------------------------------------------------
if _HAS_UI_HELPERS:
    section("Step 2 — Screening for Outliers", "Flagging and removing images that look atypical.")
else:
    st.subheader("Step 2 — Outlier screening")

st.markdown(
    """
- Flagging unusual **brightness / contrast**.  
- Goal: catch scans that are too dark/bright or that look odd, and remove them.
- We sorted out 766 images.
    """
)

lead("Examples of outliers ")
two_cols(img_outlier_examples_b, img_outlier_examples_c, "Brightness outliers", "Contrast outliers")


if st.checkbox("Show Brightness and Contrast distributions of outliers", value=False):
    two_cols(diag_b_hist,  diag_c_hist,  "Brightness histograms (277 images)", "Contrast histograms (626 images)")
    two_cols(diag_b_scatt, diag_c_scatt, "Brightness scatter",   "Contrast scatter")
    two_cols(diag_b_pair,  diag_c_pair,  "Brightness side-by-side", "Contrast side-by-side")

#with st.expander("Show diagnostic plots (distributions & scatter)"):
#    two_cols(diag_b_hist, diag_c_hist, "Brightness histograms", "Contrast histograms")
#    two_cols(diag_b_scatt, diag_c_scatt, "Brightness scatter", "Contrast scatter")
#    two_cols(diag_b_pair, diag_c_pair, "Brightness side-by-side", "Contrast side-by-side")

#-------------------------------
# STEP 3 — Matching resolution
#-------------------------------
if _HAS_UI_HELPERS:
    section("Step 3 — Matching resolutions", "Downscale the higher resolution to match the smaller one.")
else:
    st.subheader("Step 3 — Resolution harmonization")

st.markdown(
    """
- Check X-ray vs. mask resolution; **downscale the larger** to the smaller if they differ.  
- Target modeling size: **256×256**.
    """
)

#-----------------------
# STEP 4 — Mask-cropping
#-----------------------
if _HAS_UI_HELPERS:
    section("Step 4 — Mask-cropping", "Keeping lung fields and removing background.")
else:
    st.subheader("Step 4 — Mask-crop lungs")

if st.checkbox("Before and after maskcropping", value=False):
    show_img(img_sample_maskcrop)#, img_sample_maskcrop, " ", " ")

#if st.checkbox("Brightness and Contrast distributions after mask-cropping", value=False):
#    two_cols(img_bright_maskcrop, img_contrast_maskcrop, "Brightness (cropped)", "Contrast (cropped)")

#lead("Before and after applying the mask-cropping to the X-rays:")
#show_img(img_sample_maskcrop)

#lead("Brightness and Contrast distributions after mask-cropping")
#two_cols(img_bright_maskcrop, img_contrast_maskcrop, "Brightness (cropped)", "Contrast (cropped)")

#-----------------------------------------
# STEP 5 — Normalize intensities to [0, 1]
#-----------------------------------------
if _HAS_UI_HELPERS:
    section("Step 5 — Normalize intensities", "Scaling pixel values between 0 and 1 for better model training.")
else:
    st.subheader("Step 5 — Normalize intensities")

st.markdown("- Here we tranform X-rays into numpy arrays.")

if st.checkbox("Distribution before and after normalization", value=False):
    two_cols(img_bright_maskcrop, img_contrast_maskcrop, "Brightness (cropped)", "Contrast (cropped)")
    two_cols(img_bright_norm, img_contrast_norm, "Brightness (normalized)", "Contrast (normalized)")

#lead("Distributions after normalization:")
#two_cols(img_bright_norm, img_contrast_norm, "Brightness (normalized)", "Contrast (normalized)")

#-----------------------------------------
# STEP 6 — Split into Train / Val / Test (80 / 10 / 10)
#-----------------------------------------
if _HAS_UI_HELPERS:
    section("Step 6 — Train / Val / Test split", "Keep evaluation clean.")
else:
    st.subheader("Step 6 — Train / Val / Test split")

st.markdown(
    """
- Folder split (**80/10/10**), ensuring **patient-level isolation** across splits where applicable.
    """
)

#-----------------------------------------
# STEP 7 — Histogram adjustment (align sources)
#-----------------------------------------
if _HAS_UI_HELPERS:
    section("Step 7 — Histogram adjustment", "")
else:
    st.subheader("Step 7 — Histogram adjustment")

st.markdown(
    """
- Match brightness and contrast **using the Train split** as reference (per class), then apply same mapping to **Val and Test dataset**.
    """
)

if st.checkbox("Brightness and Contrast distributions after histogram adjustment", value=False):
    two_cols(img_bright_hist_adj, img_contrast_hist_adj, "Brightness (adjusted)", "Contrast (adjusted)")

#lead("Distributions after histogram adjustment:")
#two_cols(img_bright_hist_adj, img_contrast_hist_adj, "Brightness (adjusted)", "Contrast (adjusted)")

#-----------------------------------------
# STEP 8 — (Optional) Offline augmentation (Train only)
#-----------------------------------------
if _HAS_UI_HELPERS:
    section("Step 8 — Offline augmentation (Train)", "")
else:
    st.subheader("Step 8 — Offline augmentation (Train)")

st.markdown(
    """
- Create extra training variants (e.g., **horizontal flip**, small **rotations**, **brightness/contrast**, **zoom**, **crop**).  
- Applied **only on Train** for development purpose; in real training it is applied on the fly.
    """
)


#-----------------------------------------
# STEP 9 — Save artifacts for modeling
#-----------------------------------------
if _HAS_UI_HELPERS:
    section("OPTIONAL: Step 9 — Save Flattened 1D → for classical models")
else:
    st.subheader("Step 9 — Save modeling artifacts")


