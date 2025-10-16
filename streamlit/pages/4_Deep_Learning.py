# streamlit/pages/4_Deep_Learning.py
# ---------------------------------------------------------------------------
# Deep Learning page (DenseNet-121 & ResNet-50)
# - Uniform sizing (matches earlier pages)
# - Non-interactive summary with optional checkboxes
# - Model selector: DenseNet / ResNet
# ---------------------------------------------------------------------------

from pathlib import Path
import json
from PIL import Image
import streamlit as st

# ---------------- Page config & CSS (match your other pages) ----------------
IMG_WIDTH = 880        # default width for figures (px)
IMG_MAX_HEIGHT = 520   # cap height to avoid scrolling (px)

st.set_page_config(page_title="Deep Learning", page_icon="🧠", layout="wide")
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
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

def show_img(path: Path, caption: str = "", width: int = IMG_WIDTH):
    if path.exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.error(f"Missing image: {path}")

def pil_open(path: Path):
    try:
        return Image.open(path)
    except Exception:
        return None

def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return None

# -------------------------- Paths & artifacts -------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

# DenseNet block (Rita)
DN_DIR      = REPO_ROOT / "notebooks" / "Pytorch_DenseNet121_Rita"
DN_ARCH     = DN_DIR / "densenet121_arch.png"
DN_PLOTS    = DN_DIR / "Results" / "plots"
DN_ACC      = DN_PLOTS / "accuracy_curve.png"
DN_LOSS     = DN_PLOTS / "loss_curve.png"
DN_CM       = DN_PLOTS / "confusion_matrix.png"
DN_SAMPLES  = DN_PLOTS / "sample_predictions.png"

# ResNet block (Stephen)
RN_DIR        = REPO_ROOT / "reports" / "resnet50_16_224_N"
RN_ARCH       = RN_DIR / "resnet50_arch.png"  # if you add an arch PNG later
RN_TRAIN_DIR  = RN_DIR / "train"
RN_FINE_DIR   = RN_DIR / "fine"
RN_EVAL_DIR   = RN_DIR / "eval"

RN_STAGE_A    = RN_TRAIN_DIR / "train1_metrics_after_5_epochs_original_resnet50_with_Train_data_with_COVID_Non-COVID_Normal.png"
RN_STAGE_B    = RN_FINE_DIR  / "finetune_metrics_after_28_epochs_layer4_of_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_with_Train_dataset_with_COVID_Non-COVID_Normal.png"
RN_CM         = RN_EVAL_DIR  / "eval_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val_confusion_matrix.png"
RN_VAL_SAMPLES= RN_EVAL_DIR  / "eval_control_images_of_loaded_Val_data_with_COVID_Non-COVID_Normal.png"
RN_METRICS    = RN_EVAL_DIR  / "eval_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_final_validation_metrics.json"

# Explainability (ResNet)
RN_GRADCAM    = RN_EVAL_DIR / "eval_GradCAM_layer4_of_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val_data.png"
RN_HIRESCAM   = RN_EVAL_DIR / "eval_HiResCAM_layer2_of_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_with_Val_data.png"
RN_SHAP       = RN_EVAL_DIR / "eval_SHAP_plot_BS3600_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val.png"

# ------------------------------ Header --------------------------------------
st.header("Deep Learning")
st.markdown(
    "- We trained **two**  deep learning models on mask-cropped, normalized X-rays (train: 43,400; test: 5,425; val: 5,425 ).\n"
    "- **DenseNet-121** (medical X-ray weights) and **ResNet-50** (ImageNet → adapted to 3 classes). Image input was 224x224 in resolution."
)
spacer()

# ------------------------ Architecture (optional) ---------------------------
st.subheader("Model architectures")
# Stack the checkboxes vertically to avoid any overlap
if st.checkbox("DenseNet-121 architecture", value=False):
    show_img(DN_ARCH, caption="DenseNet-121 architecture")

if st.checkbox("ResNet-50 architecture", value=False):
    if RN_ARCH.exists():
        show_img(RN_ARCH, caption="ResNet-50 architecture")
    else:
        st.info("ResNet-50 architecture PNG N/A "
                f"`{RN_ARCH}` if you want it rendered here.")
spacer()

# ---------------------------- Model selector --------------------------------
model = st.selectbox("Select a model", ["DenseNet-121", "ResNet-50"])

# ============================== DenseNet ====================================
if model == "DenseNet-121":
    st.subheader("DenseNet-121 — results")
    st.markdown(
        "- Pretrained **torchxrayvision** DenseNet-121; final classifier layer replaced with **3 outputs** (COVID / Non-COVID / Normal).  \n"
        "- Strong **on-the-fly augmentations** during training; evaluation on **Val/Test** splits."
    )
    spacer()

    # Primary results (compact)
    st.markdown("**Validation/Test highlights**")
    show_img(DN_CM, caption="Confusion matrix (Test)")
    show_img(DN_SAMPLES, caption="Sample predictions (Test)")

    # Optional training curves
    if st.checkbox("Show training curves (accuracy & loss)"):
        show_img(DN_ACC, caption="Training vs Validation Accuracy")
        show_img(DN_LOSS, caption="Training vs Validation Loss")
    spacer()

# ============================== ResNet-50 ===================================
if model == "ResNet-50":
    st.subheader("ResNet-50 — results")
    st.markdown(
        "- **ImageNet-pretrained**; final FC replaced with **3 outputs** (COVID / Non-COVID / Normal).  \n"
        "- Input kept at **256×256** (grayscale repeated to 3 channels), normalized with ImageNet mean/std.  \n"
        "- **On-the-fly augmentation** in training. **~80%** of the 55k images used for **Training**."
    )
    spacer()

    # KPIs (from JSON if present)
    metrics = load_json(RN_METRICS)
    if isinstance(metrics, dict) and (("accuracy" in metrics) or ("loss" in metrics)):
        st.markdown("**Validation metrics (best checkpoint):**")
        if "accuracy" in metrics:
            st.markdown(f"- Accuracy: **{metrics['accuracy']*100:.2f}%**")
        if "loss" in metrics:
            st.markdown(f"- Cross-entropy loss: **{metrics['loss']:.4f}**")
        spacer()

    # One sanity image + confusion matrix
    show_img(RN_VAL_SAMPLES, caption="Sanity check — random Validation samples")
    show_img(RN_CM, caption="Confusion matrix (Validation)")
    spacer()

    # Stage A optional (frozen head warm-up)
    if st.checkbox("Show Stage A (frozen backbone)"):
        show_img(
            RN_STAGE_A,
            caption="Stage A: training only the new classifier head (frozen backbone)"
        )

    # Stage B main (fine-tune layer4)
    st.markdown("**Stage B: fine-tuning `layer4` + FC**")
    show_img(
        RN_STAGE_B,
        caption="Training curves during fine-tuning (`layer4` + FC)"
    )
    spacer()

    # Explainability (optional)
    if st.checkbox("Explainability: Grad-CAM / HiResCAM / SHAP"):
        show_img(RN_GRADCAM,  caption="Grad-CAM (layer4) — Validation")
        show_img(RN_HIRESCAM, caption="HiResCAM (layer2) — Validation")
        show_img(RN_SHAP,     caption="SHAP summary — Validation")
    spacer()

# ------------------------------ Closing notes -------------------------------
st.subheader("Takeaways")
st.markdown(
    "- **Both** architectures adapt well with transfer learning on preprocessed X-rays.  \n"
    "- Fine-tuning **only the last block** (`layer4`) is often sufficient for ResNet-50.  \n"
    "- Heatmaps mostly focus on lung fields — good qualitative signal; still requires clinical review."
)
