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

def show_centered_img(path: Path, caption: str = "", use_container: bool = True, width: int | None = None):
    if not path.exists():
        st.error(f"Missing image: {path}")
        return
    c1, c2, c3 = st.columns([1, 6, 1])
    with c2:
        if use_container:
            st.image(str(path), caption=caption, use_container_width=True)
        else:
            st.image(str(path), caption=caption, width=width or IMG_WIDTH)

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
DN_CM       = DN_PLOTS / "confusion_matrix_v1.png"
DN_CLFREP   = DN_PLOTS / "classification_Report_Densenet121.png"  
DN_SAMPLES  = DN_PLOTS / "sample_predictions.png"
DN_CURVES_2 = DN_PLOTS / "training_curves_side_by_side.png"  
DN_SUMMARY_IMG = DN_RESULTS / "densenet121_summary_short_streamlit.png"

# ResNet block (Stephen) — 
RN_DIR        = REPO_ROOT / "reports" / "resnet50_21_all" 
RN_SLIM       = RN_DIR / "streamlit"
RN_ARCH_3D    = RN_SLIM / "resnet50_3D.png"
RN_ARCH       = RN_SLIM / "resnet50_arch.png"  

RN_BASE_TRAIN   = RN_SLIM / "train1_metrics_after_65_epochs_layer4_of_resnet50_with_Train_data_with_COVID_Non-COVID_Normal.png"  # base training (best ~46)
RN_FINETUNE     = RN_SLIM / "finet1_metrics_after_43_epochs_layer4_of_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_with_Train_dataset_with_COVID_Non-COVID_Normal.png"  # fine-tune (best ~23)

RN_VAL_INPUTS   = RN_SLIM / "eval_control_images_of_loaded_Val_data_with_COVID_Non-COVID_Normal.png"
RN_TRUE_PLOTS   = RN_SLIM / "eval_finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_layer4_on_Train_data_B32_BEST23_epochs_Val_true_plots.png"

RN_CM         = RN_SLIM / "eval_finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_layer4_on_Train_data_B32_BEST23_epochs_Val_confusion_matrix.png"
RN_CLFREP     = RN_SLIM / "classification_report_resnet50.png"  
RN_GRADCAM    = RN_SLIM / "eval_GradCAM_layer4_of_finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_layer4_on_Train_data_B32_BEST23_epochs_Val_data.png"
RN_HIRESCAM   = RN_SLIM / "eval_HiResCAM_layer2_of_finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_layer4_on_Train_data_B32_BEST23_epochs_with_Val_data.png"
RN_SHAP       = RN_SLIM / "eval_SHAP_plot_BS3600_samples40_finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_layer4_on_Train_data_B32_BEST23_epochs_Val.png"
RN_SUMMARY_TXT= RN_SLIM / "finet1_train1_resnet50_layer4_on_Train_data_B32_BEST45_epochs_cov19_adapted_model_summary.txt"
RN_SUMMARY_IMG= RN_SLIM / "streamlit_prediction.png"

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
    show_centered_img(DN_ARCH, caption="DenseNet-121 architecture")

if st.checkbox("ResNet-50 3D architecture", value=False):
    show_centered_img(RN_ARCH_3D, caption="ResNet-50 — 3D overview", use_container=True)
if st.checkbox("ResNet-50 detailed architecture", value=False):
    if RN_ARCH.exists():
        show_centered_img(RN_ARCH, caption="ResNet-50 architecture", use_container=True)
    else:
        st.info("ResNet-50 architecture PNG not found — add it as "
                f"`{RN_ARCH.relative_to(REPO_ROOT)}` if you want it shown.")
spacer()

#---------------
# Model selector
#---------------
model = st.selectbox("Select a model", ["DenseNet-121", "ResNet-50"])

#-------------
# DenseNet-121
#-------------
if model == "DenseNet-121":
    st.subheader("Model setup")
    st.markdown(
        "- **Architecture:** DenseNet-121 (TorchXRayVision pre-trained). \n"
        "- **Modification:** replaced final layer → 3 outputs (COVID / Non-COVID / Normal).  \n"
        "- **Fine-tuning:** all layers updated to adapt to our dataset .  \n"
        "- **Key feature:** dense connections → feature reuse & better gradient flow."
    )
    spacer()

    if st.checkbox("Model summary", value=True):
        show_centered_img(DN_SUMMARY_IMG, caption="DenseNet-121 — compact model summary")

    st.subheader("Training Configuration")
    st.markdown(
        "- **Loss:** weighted cross-entropy (to balance classes). \n"
        "- **Optimizer:** Adam (lr = 1e-4). \n"
        "- **Scheduler:** ReduceLROnPlateau (auto-reduces LR on plateau)  \n"
        "- **Early stopping:** after 5 epochs without improvement. \n"
        "- **Max epochs:** 25 → best model saved automatically. \n"
    )
    spacer()

    st.subheader("Performace Overview")
    st.markdown(
        "- **Stable convergence:** smooth training & validation trends. \n"
        "- **High accuracy:** ~98-99%, minimal gap. \n"
        "- **No overfitting:** loss decreases consistently."
    )
    spacer()

    if DN_CURVES_2.exists():
        show_centered_img(DN_CURVES_2, caption="Training curves — loss & accuracy")
    else:
        # Fall back to individual curves
        if st.checkbox("Show training curves (accuracy & loss)", value=True):
            show_two_cols(DN_ACC, DN_LOSS, "Train vs Val Accuracy", "Train vs Val Loss")
    spacer()

    st.subheader("Results Summary")
    st.markdown(
        "- **Precision / Recall / F1:** 0.99 – 1.00 for all classes. \n "
        "- **Balanced performance** across COVID, Non-COVID, Normal. \n"
        "- **Confusion matrix :** almost all correct predictions.  \n"
        "- **Prediction examples:** visually consistent and accurate."
    )
    spacer()

    # CM + classification report side-by-side
    if st.checkbox("Show confusion matrix + classification report", value=True):
        show_two_cols(DN_CLFREP, DN_CM, "Classification report", "Confusion matrix")
        spacer()
    # Sample predictions image
    st.markdown("**Sample predictions**")
    show_centered_img(DN_SAMPLES, caption="Random Test samples with predicted labels")
    spacer()

#----------
# ResNet-50
#----------
if model == "ResNet-50":
    st.subheader("Model setup")
    st.markdown(
        "- **Architecture:** ResNet-50 (ImageNet ILSVRC-2012 pre-trained; ~25 mil. Parameters), never trained on xrays!  \n"
        "- **Modification:** final FC layer replaced 1000 > 3 classes (COVID/Non-COVID/Normal)  \n"
        "- **Base-training:** FC + layer4 unfrozen (~13 mil. Params), LR= 1e-5  \n"
        "- **Fine-tuning:** ALL unfrozen (~23 mil. Params), LR= 1e-6  \n"
        "- **Inputs:** 256x256 grayscale, resized to 224x224; strong on the fly augmentation."
    )   
    spacer()

    st.markdown("**Loaded images**")
    show_centered_img(RN_VAL_INPUTS, caption="Control plot for loaded images")
    spacer()

#    if st.checkbox("Show compact model summary image (ResNet)", value=True):
#        show_img(RN_SUMMARY_IMG, caption="ResNet-50 — compact model summary")

    st.subheader("Training Configuration")
    st.markdown(
        "- **Base training:** lr **1e-5**, batch **32**, up to **80 epochs**, early stopping (patience 20). **Best ≈ epoch 46**; validation accuracy typically **~98.9–99.6%**.  \n"
        "- **Fine-tuning:** **whole network trainable**, lr **1e-6**, up to **80 epochs**, early stopping (patience 20). **Best ≈ epoch 23**; validation accuracy up to **~99.85%**."

    )
    spacer()

    st.subheader("Performance Overview")
#    st.markdown(
#        "- **Validation accuracy:** consistent after **Stage B**.  \n"
#        "- **Validation loss:** steadily decreases with **Stage C**.  \n"
#        "- **High accuracy:** over 99%."
#        "- **No overfitting:** curves remain close after fine-tuning."
#    ) 
    show_centered_img(
        RN_BASE_TRAIN,
        caption="Base training — best model around epoch ~46"
    )

    spacer()

    show_centered_img(
        RN_FINETUNE,
        caption="Fine-tuning — best model around epoch ~23"
    )
    spacer()

    st.subheader("Results Summary")
    st.markdown(
        "- **Validation accuracy:** up to **~99.85%**.  \n"
        "- **Confusion matrix:** shows robust validation performance.  \n"
        "- **Classification report:** balanced precision & recall across the three classes."
    )
    spacer()

    if st.checkbox("Show confusion matrix + classification report", value=True):
        show_two_cols(
            RN_CLFREP,
            RN_CM,
            "Classification report (Validation)",
            "Confusion matrix (Validation)"
        )
        spacer()

    st.markdown("**Sample predictions (Validation)**")
    show_centered_img(RN_TRUE_PLOTS, caption="Validation predictions (true vs predicted)")
    spacer()

    st.subheader("Explainability")
    # Show SHAP by default; Grad-CAM & HiResCAM behind checkboxes
    show_centered_img(RN_SHAP, caption="SHAP summary — Validation")
    if st.checkbox("Grad-CAM summary"):
        show_centered_img(RN_GRADCAM, caption="Grad-CAM (layer4) — Validation")
    if st.checkbox("HiResCAM summary"):
        show_centered_img(RN_HIRESCAM, caption="HiResCAM (layer2) — Validation")
    spacer()

    # Optional model summary text at the very end
    with st.expander("Optional: model summary (.txt)"):
        if RN_SUMMARY_TXT.exists():
            st.code(RN_SUMMARY_TXT.read_text(encoding="utf-8", errors="ignore"))
        else:
            st.info("Model summary text not found.")

