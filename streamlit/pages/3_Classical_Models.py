# streamlit/pages/3_Classical_Models.py
# ------------------------------------------------------------
# Classical baselines & embeddings — lean, fast, 3-class first
# ------------------------------------------------------------

from pathlib import Path
import json
import streamlit as st

# ---------- Paths ----------
REPO_ROOT = Path(__file__).resolve().parents[2]
FIG_DIR   = REPO_ROOT / "reports" / "figures_UMAP_t-SNE_PCA_LDA"
ARTIF_DIR = REPO_ROOT / "artifacts" / "classical"
METRICS_PATH = ARTIF_DIR / "metrics.json"

# ---------- Page config ----------
st.set_page_config(page_title="Classical models", page_icon="", layout="wide")

# narrow the main content column globally (e.g., to ~1100px)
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

# ---------- tiny CSS ----------
st.markdown("""
<style>
  .title  { font-size: 1.6rem; font-weight: 700; margin: .2rem 0 .6rem 0; }
  .lead   { color: rgba(240,240,255,.9); font-size: 0.98rem; margin:.2rem 0 .4rem 0;}
  .card   { background: rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08);
            border-radius:14px; padding:1rem 1.1rem; box-shadow:0 6px 24px rgba(0,0,0,0.12);
            margin-bottom: .8rem; }
  .deadend{ font-size:1.4rem; font-weight:800; color:#ff6b6b; letter-spacing:.5px; }
</style>
""", unsafe_allow_html=True)

def show_img(path: Path, caption: str = ""):
    if path.exists():
        st.image(str(path), use_container_width=True, caption=caption)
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

# ---------- Title & micro-intro ----------
st.markdown('<div class="title">Classical Models</div>', unsafe_allow_html=True)
st.caption("Goal: see how far we can go with **classical** methods.")

# ---------- What we did (one-liners) ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**In short:**")
    st.markdown("- Flattened **256×256** arrays.")
    st.markdown("- Dimensionality reduction with **PCA**; 2D views with **t-SNE/UMAP**.")
    st.markdown("- Simple linear classifier (**LDA**)")
    st.markdown('</div>', unsafe_allow_html=True)

metrics = load_metrics()
pca3 = metrics["pca_95_var_components"]["three_class"]
pca2 = metrics["pca_95_var_components"]["two_class"]

# ---------- PCA (explain variance briefly) ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**PCA — how many dimensions matter?**")
    st.markdown(
        f'<p class="lead">To cover ~95% of image variance we still need '
        f'<b>~{pca3}</b> components (3-class).</p>',
        unsafe_allow_html=True
    )
    show_img(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_PCA_variance_capture.png",
             "Cumulative explained variance — 3 classes")
    if st.checkbox("Show 2-class PCA variance"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Normal_PCA_variance_capture.png",
                 f"Cumulative explained variance — 2 classes (~{pca2} comps for 95%)")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------- Embeddings (2D views) ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**t-SNE plots**")
    st.markdown('<p class="lead">Little separation, lots of overlap.</p>', unsafe_allow_html=True)

    # t-SNE (3C default)
    show_img(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_t-SNE.png",
             "t-SNE — 3 classes")
    if st.checkbox("Show 2-class t-SNE"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Normal_t-SNE.png", "t-SNE — 2 classes")

    # UMAP (best scatter; 3C default)
    show_img(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_best_scatterplot_on_859_dimensions.png",
             "3-class UMAP (best scatter)")
    if st.checkbox("Show 2-class UMAP (best scatter)"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_best_scatterplot_on_815_dimensions.png",
                 "UMAP (best scatter) — 2 classes")

    # Full manual searches behind their own checkboxes
    if st.checkbox("Show FULL UMAP manual search — 3 classes"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_UMAP_manual_search_859_dimensions.png",
                 "UMAP manual search grid — 3 classes")
    if st.checkbox("Show FULL UMAP manual search — 2 classes"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Normal_UMAP_manual_search_815_dimensions.png",
                 "UMAP manual search grid — 2 classes")

    st.markdown('</div>', unsafe_allow_html=True)

# ---------- LDA baseline ----------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("**LDA baseline (Val)**")
    st.markdown(
        f'<p class="lead">Accuracy: <b>{metrics["lda"]["three_class"]["accuracy"]:.3f}</b> (3-class). '
        'Better than chance, but still weak.</p>',
        unsafe_allow_html=True
    )
    show_img(FIG_DIR / "Val-dataset_with_COVID_Non-COVID_Normal_LDA_Analysis.png",
             "LDA confusion matrix — 3 classes")
    if st.checkbox("Show 2-class LDA confusion matrix"):
        show_img(FIG_DIR / "Val-dataset_with_COVID_Normal_LDA_Analysis.png",
                 f"LDA confusion matrix — 2 classes (accuracy ≈ {metrics['lda']['two_class']['accuracy']:.3f})")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------- Big conclusion ----------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="deadend">Conclusion: Classical models are a DEAD END</div>', unsafe_allow_html=True)
#st.markdown(
#    "- High intrinsic dimensionality even after PCA.\n"
#    "- 2D embeddings show overlap → linear models struggle.\n"
#    "- We’ll move to **deep transfer learning** for localized lung cues."
#)
st.markdown('</div>', unsafe_allow_html=True)
