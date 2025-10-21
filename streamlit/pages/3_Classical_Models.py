# streamlit/pages/3_Classical_Models.py
# ------------------------------------------------------------
# Classical baselines & embeddings — compact, 3-class first
# ------------------------------------------------------------

from pathlib import Path
import json
import streamlit as st

# -------- Global sizing (tweak here) --------
IMG_WIDTH = 880        # default width for figures (px)
IMG_MAX_HEIGHT = 520   # cap height to avoid scrolling (px)

# -------- Page config & CSS (match other pages) --------
st.set_page_config(page_title="Classical models", page_icon="📐", layout="wide")
st.markdown(f"""
<style>
  .main .block-container {{
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }}
  .stImage img {{
    max-height: {IMG_MAX_HEIGHT}px !important;
    object-fit: contain !important;
  }}
  .spacer {{ height: 0.6rem; }}
  .lead {{ margin: 0.2rem 0 0.4rem 0; font-size: 0.98rem; }}
  .deadend {{ font-size: 1.4rem; font-weight: 800; color: #ff6b6b; letter-spacing: .5px; }}
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

# ---------------- Paths ----------------
REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR   = REPO_ROOT / "reports" / "figures_UMAP_t-SNE_PCA_LDA"
ARTIF_DIR = REPO_ROOT / "artifacts" / "classical"
METRICS_PATH = ARTIF_DIR / "metrics.json"

# -------------- Helpers ---------------
def show_img(path: Path, caption: str = "", width: int = IMG_WIDTH):
    if path.exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.error(f"Missing image: {path}")

def load_metrics() -> dict:
    defaults = {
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

metrics = load_metrics()
pca3 = metrics["pca_95_var_components"]["three_class"]
pca2 = metrics["pca_95_var_components"]["two_class"]

# ---------------- Header ----------------
st.header("Classical Models")
st.markdown("How far can we get with classical models?")
spacer()

# =============== PCA ====================
st.subheader("Principal Component Analysis (PCA)")
st.markdown(
    f"- To cover ~95% of variance (3-class), we still need **~{pca3} components**"
)
st.markdown("**Cumulative explained variance — 3 classes**")
show_img(
    FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_PCA_variance_capture.png",
    caption="Cumulative explained variance — 3 classes"
)
if st.checkbox("Show 2-class PCA variance"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Normal_PCA_variance_capture.png",
        caption=f"Cumulative explained variance — 2 classes (~{pca2} comps for 95%)"
    )
spacer()

# 2D Visualization
st.subheader("2D visualization — UMAP and t-SNE")

#st.markdown(
#    "- 2D views help *visualize* structure but don’t improve the model directly.\n"
#    "- We observe **limited separation** and **overlap** between classes."
#)

# Full UMAP manual searches behind checkboxes (WITH captions)
if st.checkbox("FULL UMAP manual search — 3 classes"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_manual_search_859_dimensions.png",
        caption="UMAP manual search grid — 3 classes",
        width=1000
    )
if st.checkbox("FULL UMAP manual search — 2 classes"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_manual_search_815_dimensions.png",
        caption="UMAP manual search grid — 2 classes",
        width=1000
    )

spacer()

# UMAP first (best scatter; 3C default)
st.markdown("**UMAP — best scatter (3 classes)**")
#st.caption("Best scatter chosen via a small RandomForest-guided hyperparameter search.")
show_img(
    FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_best_scatterplot_on_859_dimensions.png",
    caption="UMAP best scatter — 3 classes (RandomForest-guided hyperparam selection)"
)

if st.checkbox("2-class UMAP (best scatter)"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_best_scatterplot_on_815_dimensions.png",
        caption="UMAP best scatter — 2 classes"
    )

spacer()

# t-SNE after UMAP
st.markdown("**t-SNE — 3 classes**")
show_img(
    FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_t-SNE.png",
    caption="t-SNE — 3 classes"
)
if st.checkbox("2-class t-SNE"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Normal_t-SNE.png",
        caption="t-SNE — 2 classes"
    )

spacer()

# ============== LDA =====================
st.subheader("LDA Confusion Matrix")
#st.markdown(
#    f"- Simple **linear discriminant analysis** on flattened/PCA features (Val): "
#    f"**{metrics['lda']['three_class']['accuracy']:.3f}** (3-class)."
#)

show_img(
    FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_LDA_Analysis.png",
    caption="LDA confusion matrix — 3 classes"
)
if st.checkbox("2-class LDA confusion matrix"):
    show_img(
        FIG_DIR / "Val-dataset_with_COVID_Normal_LDA_Analysis.png",
        caption=f"LDA confusion matrix — 2 classes (accuracy ≈ {metrics['lda']['two_class']['accuracy']:.3f})"
    )
spacer()

# ============ Conclusion ================
st.markdown("<div class='deadend'>Conclusion: Classical models are a DEAD END</div>", unsafe_allow_html=True)
