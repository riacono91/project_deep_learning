import json
from pathlib import Path
from PIL import Image
import streamlit as st

# ---------- Paths ----------
# pages/ -> streamlit/ -> repo root
ROOT = Path(__file__).parents[2]
DL_REPORTS = ROOT / "reports" / "results_resnet50_output10_256"

# Filenames we saw in your listing
FIG_CONTROL_TRAIN = DL_REPORTS / "control_images_of_loaded_Train-dataset_with_COVID_Non-COVID_Normal.png"
FIG_CONTROL_VAL   = DL_REPORTS / "control_images_of_loaded_Val-dataset_with_COVID_Non-COVID_Normal.png"
FIG_TRAIN_METRICS = DL_REPORTS / "training_metrics_after_5_epochs_original_resnet50_with_Train-dataset_with_COVID_Non-COVID_Normal_batch_size_32.png"
FIG_RETRAIN_METRICS = DL_REPORTS / "training_metrics_after_47_epochs_retraining_layer4_of_resnet50_with_Train-dataset_with_COVID_Non-COVID_Normal.png"
FIG_GRADCAM = DL_REPORTS / "Grad-CAM_plot_per_class_on_layer4_of_resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs_with_Val_dataset.png"
FIG_HIRESCAM = DL_REPORTS / "HiResCAM_plot_per_class_on_layer2_of_resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs_with_Val_dataset.png"
JSON_FINAL = DL_REPORTS / "resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs_reloaded_final_validation_metrics.json"

BEST_PTH = DL_REPORTS / "resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs.pth"

# ---------- Small helpers ----------
def image_or_note(path: Path, caption: str = "", use_column_width=True):
    if path.exists():
        st.image(str(path), caption=caption, use_column_width=use_column_width)
    else:
        st.info(f"Missing file: `{path}`")

@st.cache_data(show_spinner=False)
def load_final_metrics(json_path: Path):
    if not json_path.exists():
        return None
    try:
        with open(json_path, "r") as f:
            return json.load(f)
    except Exception:
        return None

# ---------- Page ----------
st.title("Deep Learning")
st.caption("Transfer learning with ResNet50 — fast overview using cached results (no training run).")

# Quick bullets
st.markdown(
    """
- **Backbone:** ResNet50 pretrained on ImageNet  
- **Task:** 3-class CXR classification — *COVID / Non-COVID / Normal*  
- **Data split:** Train / Val / Test from preprocessed 256×256 NPY images  
- **Training recipe:**  
  - Round 1 — freeze backbone, train new head (5 epochs)  
  - Round 2 — unfreeze **layer4** for fine-tuning with small LR + early stopping  
- **Explainability:** Grad-CAM & HiResCAM visualisations on Val set
""")

st.subheader("1) Data sanity check")
c1, c2 = st.columns(2)
with c1:
    image_or_note(FIG_CONTROL_TRAIN, "Random Train samples (per class)")
with c2:
    image_or_note(FIG_CONTROL_VAL, "Random Val samples (per class)")

st.subheader("2) Training curves")
c3, c4 = st.columns(2)
with c3:
    image_or_note(FIG_TRAIN_METRICS, "Frozen backbone — 5 epochs")
with c4:
    image_or_note(FIG_RETRAIN_METRICS, "Fine-tune layer4 — early-stopped")

st.subheader("3) Validation metrics (reloaded best checkpoint)")
metrics = load_final_metrics(JSON_FINAL)
if metrics is None:
    st.info(f"Metrics JSON not found: `{JSON_FINAL}`")
else:
    acc = metrics.get("accuracy")
    loss = metrics.get("loss")
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Accuracy (Val)", f"{acc*100:.2f}%" if acc is not None else "—")
    with m2:
        st.metric("Cross-entropy loss (Val)", f"{loss:.4f}" if loss is not None else "—")

st.subheader("4) Explainability snapshots")
c5, c6 = st.columns(2)
with c5:
    image_or_note(FIG_GRADCAM, "Grad-CAM — layer4 (Val)")
with c6:
    image_or_note(FIG_HIRESCAM, "HiResCAM — layer2 (Val)")

# Optional: very large download (≈94 MB). Keep commented for presentations.
with st.expander("Model artifact (optional)"):
    if BEST_PTH.exists():
        st.write(f"Best checkpoint: `{BEST_PTH.name}`")
        with open(BEST_PTH, "rb") as f:
            st.download_button(
                label="Download .pth (big file)",
                data=f,
                file_name=BEST_PTH.name,
                mime="application/octet-stream"
            )
    else:
        st.info("Best checkpoint file not found.")
