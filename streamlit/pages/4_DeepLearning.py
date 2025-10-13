# streamlit/pages/4_DeepLearning.py
# -----------------------------------------------------------------------------
# Non-interactive Deep Learning page (ResNet-50 TL)
# - Shows: processing steps (for this model), model adjustments, and results
# - Uses exported figures from reports/results_resnet50_output10_256
# - Avoids widgets/downloads/expanders; only static text + images
# -----------------------------------------------------------------------------

from pathlib import Path
import json
from PIL import Image
import streamlit as st

# --- Page config (simple to avoid any title clipping) ------------------------
st.set_page_config(page_title="Deep Learning", page_icon="🧠", layout="centered")

# --- Paths -------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DL_DIR = REPO_ROOT / "reports" / "results_resnet50_output10_256"

# Final validation metrics (JSON produced by the evaluation notebook)
METRICS_JSON = DL_DIR / (
    "resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_"
    "BESTMODEL_after_37_epochs_reloaded_final_validation_metrics.json"
)

# Figures we will show (order = storyline)
FIG_FILES = [
    "control_images_of_loaded_Val-dataset_with_COVID_Non-COVID_Normal.png",
    "control_images_of_loaded_Train-dataset_with_COVID_Non-COVID_Normal.png",
    "training_metrics_after_5_epochs_original_resnet50_with_Train-dataset_with_COVID_Non-COVID_Normal_batch_size_32.png",
    "training_metrics_after_47_epochs_retraining_layer4_of_resnet50_with_Train-dataset_with_COVID_Non-COVID_Normal.png",
    "Grad-CAM_plot_per_class_on_layer4_of_resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs_with_Val_dataset.png",
    "HiResCAM_plot_per_class_on_layer2_of_resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs_with_Val_dataset.png",
]

# --- Small helpers -----------------------------------------------------------
def _load_img(path: Path):
    try:
        return Image.open(path)
    except Exception:
        return None

def _load_metrics(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None

# --- Title + brief intro -----------------------------------------------------
st.title("Deep Learning — ResNet-50 (Transfer Learning)")

st.markdown(
    """
This page summarizes, **without any interaction**, what we did for the deep learning model:
1) how the **data** was prepared for the network,  
2) what we **changed** in the model and how we trained it, and  
3) the **results** (metrics + exported figures).  
"""
)

# --- Section: Processing for this model --------------------------------------
st.header("Data processing used by the model")

st.markdown(
    """
- Start from **mask-cropped, normalized 256×256** grayscale X-rays.  
- Convert grayscale → **3 channels** (repeat) for ResNet-50 compatibility.  
- **Resize to 256×256** (kept square to match our preprocessing).  
- **Normalize** with the **ImageNet mean/std** used by ResNet-50.  
- **Augment (train only):** small brightness/contrast jitter, slight affine transforms (±10°/±5%), horizontal flip.  
"""
)

# --- Section: Model & training changes ---------------------------------------
st.header("Model and training")

st.markdown(
    """
- **Backbone:** `ResNet-50` with **ImageNet** pre-trained weights.  
- **Head changed:** final FC → **3 outputs**: {COVID, Non-COVID, Normal}.  
- **Stage A (warm-up):** freeze backbone, train only the new FC (Adam, lr≈1e-2, ~5 epochs).  
- **Stage B (fine-tune):** unfreeze **`layer4`** + FC, **small lr≈1e-5**, early stopping on validation accuracy (best around ~epoch 37).  
- **Batch size:** 32. **Device:** GPU when available.  
"""
)

# --- Section: Results (metrics + figures) ------------------------------------
st.header("Results")

# KPIs (plain text, no widgets)
metrics = _load_metrics(METRICS_JSON)
if isinstance(metrics, dict):
    acc = metrics.get("accuracy", None)
    loss = metrics.get("loss", None)
    if acc is not None or loss is not None:
        st.markdown("**Validation metrics (best checkpoint reloaded):**")
        if acc is not None:
            st.markdown(f"- Accuracy: **{acc*100:.2f}%**")
        if loss is not None:
            st.markdown(f"- Cross-entropy loss: **{loss:.4f}**")

# Figures in a fixed storyline order (only show if present)
for fname in FIG_FILES:
    fpath = DL_DIR / fname
    img = _load_img(fpath)
    if img:
        # Provide a short caption explaining why the figure is here
        if "control_images_of_loaded_Val" in fname:
            cap = "Sanity check — random samples from **Validation** split (class balance & quality)."
        elif "control_images_of_loaded_Train" in fname:
            cap = "Sanity check — random samples from **Train** split (augmentation is applied during training)."
        elif "training_metrics_after_5_epochs_original_resnet50" in fname:
            cap = "Stage A (frozen backbone): loss/accuracy evolution while training only the new classifier head."
        elif "training_metrics_after_47_epochs_retraining_layer4" in fname:
            cap = "Stage B (fine-tuning `layer4`): training curves with early stopping; best checkpoint selected."
        elif "Grad-CAM" in fname or "GradCAM" in fname:
            cap = "Explainability — **Grad-CAM** heatmaps (layer4): coarse focus over lung regions by class."
        elif "HiResCAM" in fname:
            cap = "Explainability — **HiResCAM** heatmaps (layer2): sharper relevance maps complementing Grad-CAM."
        else:
            cap = None

        st.image(img, use_container_width=True, caption=cap)

# --- Section: Quick takeaways -------------------------------------------------
st.header("Key takeaways")

st.markdown(
    """
- Transfer learning + a short fine-tune of **`layer4`** works well on these X-rays.  
- Training curves are stable; sanity checks confirm splits and labels look right.  
- Heatmaps mostly focus on lung fields; this should be reviewed with clinicians.  
- We will compare this model to another architecture and add a demo later.  
"""
)

