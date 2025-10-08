# streamlit/pages/3_ClassicalModels.py
# -----------------------------------
# This page presents the "Classical models".
# It only loads PNGs/JSON from the repo.
#
# Paths are resolved relative to this file, so it works on any machine.

from pathlib import Path
import json
import streamlit as st

# ---------- Resolve important paths ----------
# __file__ -> .../streamlit/pages/3_ClassicalModels.py
# parents[1] -> .../streamlit
# parents[2] -> .../ (repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = REPO_ROOT / "reports" / "figures_UMAP_t-SNE_PCA_LDA"
ARTIF_DIR = REPO_ROOT / "artifacts" / "classical"
METRICS_PATH = ARTIF_DIR / "metrics.json"

# ---------- Optional UI helpers (won't crash if missing) ----------
_HAS_UI_HELPERS = False
try:
    # If you created a shared styling module earlier, import it
    from streamlit.ui_helpers import inject_base_css  # type: ignore
    _HAS_UI_HELPERS = True
except Exception:
    pass

# ---------- Light CSS (keeps it clean and "X-ray-ish") ----------
def _inject_local_css() -> None:
    css = """
    <style>
      /* Headings with subtle X-ray blue accent */
      .xray-title { font-size: 1.8rem; font-weight: 700; margin: 0.4rem 0 0.6rem 0; }
      .xray-sub { font-size: 1.05rem; color: rgba(240, 248, 255, 0.85); margin-bottom: 0.5rem; }
      /* Cards */
      .soft-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.12);
        margin-bottom: 0.8rem;
      }
      /* Small paragraph to lead a figure or a block */
      .figure-lead { margin: 0.2rem 0 0.4rem 0; font-size: 0.98rem; color: rgba(250,250,255,0.9); }
      /* Use slimmer default image borders */
      .stImage img { border-radius: 10px; }
      /* Tiny spacer class */
      .spacer { height: 0.5rem; }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# ---------- Small helpers ----------
def _br(lines: int = 1) -> None:
    """Insert light vertical space without using st.divider()."""
    st.markdown("<br>" * lines, unsafe_allow_html=True)

def load_metrics() -> dict:
    """Load metrics.json if present; else fallback to known defaults."""
    defaults = {
        "splits": {
            "three_class": {"train": 4340, "test": 1085},
            "two_class":   {"train": 2859, "test": 715}
        },
        "pca_95_var_components": {"three_class": 859, "two_class": 815},
        "lda": {
            "three_class": {"accuracy": 0.4627},
            "two_class":   {"accuracy": 0.5259}
        }
    }
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return defaults
    return defaults

def show_image(path: Path, caption: str = "", width: str = "stretch") -> None:
    """Display an image if it exists; otherwise show a neat error."""
    if path.exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.error(f"Missing image: {path}")

# ---------- Page body ----------
if _HAS_UI_HELPERS:
    inject_base_css()  # if your shared CSS exists, use it
_inject_local_css()

# Title & Summary
st.markdown('<div class="xray-title">Classical models — baselines & embeddings</div>', unsafe_allow_html=True)
st.write(
    "We establish fast, reproducible baselines on flattened, normalized X-rays. "
    "These results validate preprocessing and set a reference before CNNs."
)

_br()

# A) Data & representation (quick facts)
with st.container():
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown("**Data & representation**", unsafe_allow_html=True)
    st.write("- Input: flattened 256×256 grayscale (post-normalization).")
    st.write("- Two setups: 3-class (COVID / Non-COVID / Normal) and 2-class (COVID vs Normal).")
    st.write("- Light filtering: keep top 90% pixels by ANOVA F-score (SelectPercentile).")
    st.markdown('</div>', unsafe_allow_html=True)

# Show importance masks (3C and 2C)
col1, col2 = st.columns(2)
with col1:
    st.caption("Top-90% pixel mask — 3 classes (green kept, red discarded)")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_importance_mask_for_90%.png")
with col2:
    st.caption("Top-90% pixel mask — 2 classes (COVID vs Normal)")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_importance_mask_for_90%.png")

_br()

# B) PCA: how many dimensions matter?
metrics = load_metrics()
pca_3c = metrics["pca_95_var_components"]["three_class"]
pca_2c = metrics["pca_95_var_components"]["two_class"]

with st.container():
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown("**PCA findings**", unsafe_allow_html=True)
    st.write(
        f"- 95% variance requires ~**{pca_3c} comps** (3-class) and ~**{pca_2c} comps** (2-class). "
        "Even after PCA, the problem remains high-dimensional."
    )
    st.markdown('</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    st.caption("Cumulative variance — 3 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_PCA_variance_capture.png")
with col4:
    st.caption("Cumulative variance — 2 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_PCA_variance_capture.png")

# Optional: Eigenimages panels (nice for discussion)
_br()
col5, col6 = st.columns(2)
with col5:
    st.caption("First components (eigenimages) — 3 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_pca_components_859.png")
with col6:
    st.caption("First components (eigenimages) — 2 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_pca_components_815.png")

_br()

# C) Embeddings: t-SNE and UMAP (read-only, precomputed)
with st.container():
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown("**Embedding views (2D)**", unsafe_allow_html=True)
    st.write(
        "t-SNE and UMAP on PCA features show partial separation and overlap "
        "(especially Non-COVID vs Normal)."
    )
    st.markdown('</div>', unsafe_allow_html=True)

col7, col8 = st.columns(2)
with col7:
    st.caption("t-SNE grid — 3 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_t-SNE.png")
with col8:
    st.caption("t-SNE grid — 2 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_t-SNE.png")

_br()
col9, col10 = st.columns(2)
with col9:
    st.caption("UMAP best scatter — 3 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_best_scatterplot_on_859_dimensions.png")
with col10:
    st.caption("UMAP best scatter — 2 classes")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_best_scatterplot_on_815_dimensions.png")

# The full UMAP manual search grids are very large images; put them behind expanders
with st.expander("Show full UMAP manual search (large images) — 3 classes"):
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_manual_search_859_dimensions.png")
with st.expander("Show full UMAP manual search (large images) — 2 classes"):
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_manual_search_815_dimensions.png")

_br()

# D) Baseline classifier: LDA
acc_3c = metrics["lda"]["three_class"]["accuracy"]
acc_2c = metrics["lda"]["two_class"]["accuracy"]

with st.container():
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.markdown("**LDA baseline (hold-out in Val)**", unsafe_allow_html=True)
    st.write(f"- 3-class LDA accuracy ≈ **{acc_3c:.3f}**")
    st.write(f"- 2-class LDA accuracy ≈ **{acc_2c:.3f}**")
    st.write("A basic linear baseline — better than chance, but substantial headroom remains.")
    st.markdown('</div>', unsafe_allow_html=True)

col11, col12 = st.columns(2)
with col11:
    st.caption("LDA confusion matrix — 3 classes (Val)")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_LDA_Analysis.png")
with col12:
    st.caption("LDA confusion matrix — 2 classes (Val)")
    show_image(FIG_DIR / "Val-dataset_with_COVID_Normal_LDA_Analysis.png")

# Optional: you also have a Test confusion matrix for 3C
with st.expander("Show LDA confusion matrix — 3 classes (Test)"):
    show_image(FIG_DIR / "Test-dataset_with_COVID_Non-COVID_Normal_LDA_Analysis.png")

_br()

# E) Takeaways
st.markdown('<div class="xray-title">Key takeaways</div>', unsafe_allow_html=True)
st.write("- Classical baselines beat chance but struggle with overlapping manifolds.")
st.write("- Even after PCA, hundreds of components are needed → still high-dimensional.")
st.write("- Next: stronger classical baselines (SVM/LogReg on PCA) → then CNNs/transfer learning for localized lung cues.")
