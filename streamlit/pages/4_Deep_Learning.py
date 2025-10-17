# streamlit/pages/4_Deep_Learning.py
# -----------------------------------------------------------------------------
# Deep Learning (DenseNet-121 & ResNet-50) — uniform structure & sizing
# Inputs → Training → Results → Explainability → (optional) Model summary
# -----------------------------------------------------------------------------

from pathlib import Path
import json
import streamlit as st

# ---------------- Page config & CSS (match other pages) ----------------
IMG_WIDTH = 880        # single-image width (px)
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
  .lead   {{ margin: 0.2rem 0 0.4rem 0; font-size: 0.98rem; }}
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

def show_img(path: Path, caption: str = "", width: int = IMG_WIDTH):
    if path.exists():
        st.image(str(path), caption=caption, width=width)
    else:
        st.error(f"Missing image: {path}")

def show_two_cols(left_path: Path, right_path: Path, left_cap: str = "", right_cap: str = ""):
    c1, c2 = st.columns(2, gap="large")
    with c1:
        if left_path.exists():
            st.image(str(left_path), use_container_width=True, caption=left_cap or None)
        else:
            st.error(f"Missing image: {left_path}")
    with c2:
        if right_path.exists():
            st.image(str(right_path), use_container_width=True, caption=right_cap or None)
        else:
            st.error(f"Missing image: {right_path}")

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
DN_RESULTS  = DN_DIR / "Results"
DN_PLOTS    = DN_RESULTS / "plots"
DN_ACC      = DN_PLOTS / "accuracy_curve.png"
DN_LOSS     = DN_PLOTS / "loss_curve.png"
DN_CM       = DN_PLOTS / "confusion_matrix.png"
DN_CLFREP   = DN_PLOTS / "classification_Report_Densenet121.png"  # provided
DN_SAMPLES  = DN_PLOTS / "sample_predictions.png"
DN_CURVES_2 = DN_PLOTS / "training_curves_side_by_side.png"  # optional alt

# ResNet block (Stephen) — use the streamlined /streamlit folder you prepared
RN_DIR        = REPO_ROOT / "reports" / "resnet50_16_224_N"
RN_SLIM       = RN_DIR / "streamlit"
RN_ARCH       = RN_SLIM / "resnet50_arch.png"  # if you add one later
RN_STAGE_A    = RN_SLIM / "train1_metrics_after_5_epochs_original_resnet50_with_Train_data_with_COVID_Non-COVID_Normal.png"
RN_STAGE_B    = RN_SLIM / "finetune_metrics_after_28_epochs_layer4_of_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_with_Train_dataset_with_COVID_Non-COVID_Normal.png"
RN_STAGE_C    = RN_SLIM / "train1_metrics_after_60_epochs_layer4_of_resnet50_with_Train_data_with_COVID_Non-COVID_Normal.png"  # optional long run
RN_VAL_SAMPLES= RN_SLIM / "eval_control_images_of_loaded_Val_data_with_COVID_Non-COVID_Normal.png"
RN_CM         = RN_SLIM / "eval_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val_confusion_matrix.png"
RN_CLFREP     = RN_SLIM / "classification_report_resnet50.png"  # you said you'll add later; optional
RN_GRADCAM    = RN_SLIM / "eval_GradCAM_layer4_of_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val_data.png"
RN_HIRESCAM   = RN_SLIM / "eval_HiResCAM_layer2_of_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_with_Val_data.png"
RN_SHAP       = RN_SLIM / "eval_SHAP_plot_BS3600_finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs_Val.png"
RN_SUMMARY_TXT= RN_SLIM / "train1_resnet50_cov19_adapted_model_summary.txt"

# ------------------------------ Header --------------------------------------
st.header("Deep Learning")
st.markdown(
    "- Two transfer-learning models trained on **mask-cropped, normalized** chest X-rays.  \n"
    "- **DenseNet-121** (medical X-ray weights) and **ResNet-50** (ImageNet → 3 classes).  \n"
    "- Input resolution **224×224** (ResNet uses grayscale→3-ch; DenseNet uses 1-ch)."
)
spacer()

# Optional: architectures (checkboxes)
st.subheader("Model architectures")
if st.checkbox("DenseNet-121 architecture", value=False):
    show_img(DN_ARCH, caption="DenseNet-121 architecture")
if st.checkbox("ResNet-50 architecture", value=False):
    if RN_ARCH.exists():
        show_img(RN_ARCH, caption="ResNet-50 architecture")
    else:
        st.info("ResNet-50 architecture PNG not found — add it as "
                f"`{RN_ARCH.relative_to(REPO_ROOT)}` if you want it shown.")
spacer()

# ---------------------------- Model selector --------------------------------
model = st.selectbox("Select a model", ["DenseNet-121", "ResNet-50"])

# ============================== DenseNet-121 =================================
if model == "DenseNet-121":
    st.subheader("Inputs & setup")
    st.markdown(
        "- **Backbone:** `torchxrayvision` DenseNet-121 (pretrained on large X-ray corpora) → head replaced with **3 outputs** "
        "(COVID, Non-COVID, Normal).  \n"
        "- **Preprocessing:** 1-channel tensors; values mapped to **[-1024, 1024]** (as in training script).  \n"
        "- **Augmentation:** strong on-the-fly (flip/rotation/affine/jitter/crop).  \n"
        "- **Splits:** Train/Val/Test from the preprocessed dataset."
    )
    spacer()

    st.subheader("Training")
    if DN_CURVES_2.exists():
        show_img(DN_CURVES_2, caption="Training curves — accuracy & loss (side-by-side)")
    else:
        # Fall back to individual curves
        if st.checkbox("Show training curves (accuracy & loss)", value=True):
            show_two_cols(DN_ACC, DN_LOSS, "Train vs Val Accuracy", "Train vs Val Loss")
    spacer()

    st.subheader("Results")
    # CM + classification report side-by-side (checkbox)
    if st.checkbox("Show confusion matrix + classification report", value=True):
        show_two_cols(DN_CM, DN_CLFREP, "Confusion matrix (Test)", "Classification report (Test)")
        spacer()
    # Sample predictions image
    st.markdown("**Sample predictions**")
    show_img(DN_SAMPLES, caption="Random Test samples with predicted labels")
    spacer()

    # Closing notes (your text)
    st.markdown(
        "- The model achieved around **98–99%** accuracy on the **test** set.  \n"
        "- Learning curves show smooth convergence without overfitting; the confusion matrix indicates excellent separation.  \n"
        "- Most errors occurred between **COVID** and **Normal** cases, which can share similar radiographic patterns."
    )

# ============================== ResNet-50 ====================================
if model == "ResNet-50":
    st.subheader("Inputs & setup")
    st.markdown(
        "- **Backbone:** ResNet-50 pretrained on **ImageNet** (never trained on X-rays); final FC replaced with **3 outputs**.  \n"
        "- **Preprocessing:** grayscale repeated to **3 channels**, resized to **224×224**, normalized with **ImageNet mean/std**.  \n"
        "- **Augmentation:** strong on-the-fly (flip/affine/brightness/contrast).  \n"
        "- **Training share:** ~**80%** of the ~55k images used for training."
    )
    spacer()

    st.subheader("Training")
    # Two key stages next to each other, to mirror your request
    st.markdown("**Stage A → Stage B**")
    show_two_cols(
        RN_STAGE_A,
        RN_STAGE_B,
        "Stage A — warm-up (frozen backbone, train new head)",
        "Stage B — fine-tune `layer4` + FC (best setting)"
    )
    # Optional long-run training curve as a third view
    if RN_STAGE_C.exists():
        if st.checkbox("Show extended training curve (Stage C / long run)"):
            show_img(RN_STAGE_C, caption="Extended training run (layer4 fine-tune)")
    spacer()

    st.subheader("Results")
    # “What we feed” sanity check (Val samples), then final CM at end
    st.markdown("**Sanity check (Validation samples)**")
    show_img(RN_VAL_SAMPLES, caption="Random Validation samples used for evaluation")
    spacer()

    # CM + classification report side-by-side (checkbox)
    if st.checkbox("Show confusion matrix + classification report", value=True):
        show_two_cols(
            RN_CM,
            RN_CLFREP,
            "Confusion matrix (Validation)",
            "Classification report (Validation)"
        )
    else:
        show_img(RN_CM, caption="Confusion matrix (Validation)")
    spacer()

    st.subheader("Explainability")
    # Show SHAP by default; Grad-CAM & HiResCAM behind checkboxes
    show_img(RN_SHAP, caption="SHAP summary — Validation")
    if st.checkbox("Show Grad-CAM"):
        show_img(RN_GRADCAM, caption="Grad-CAM (layer4) — Validation")
    if st.checkbox("Show HiResCAM"):
        show_img(RN_HIRESCAM, caption="HiResCAM (layer2) — Validation")
    spacer()

    # Optional model summary text at the very end
    with st.expander("Optional: model summary (.txt)"):
        if RN_SUMMARY_TXT.exists():
            st.code(RN_SUMMARY_TXT.read_text(encoding="utf-8", errors="ignore"))
        else:
            st.info("Model summary text not found.")

# ------------------------------ Takeaways -----------------------------------
spacer()
st.subheader("Takeaways")
st.markdown(
    "- **Both** architectures adapt well with transfer learning on the prepared X-rays.  \n"
    "- Fine-tuning only **the last block** (`layer4`) often suffices for ResNet-50.  \n"
    "- Explainability highlights lung regions; clinical review is still essential."
)
