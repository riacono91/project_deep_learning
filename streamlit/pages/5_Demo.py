# streamlit/pages/5_Demo.py
# --------------------------------------------------------------------
# Demo (npy-first): choose model -> choose npy -> prediction
# --------------------------------------------------------------------

from pathlib import Path
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# Optional DenseNet dependency
try:
    import torchxrayvision as xrv
    _HAS_XRV = True
except Exception:
    _HAS_XRV = False

#-------------------
# Page configuration
#-------------------
IMG_MAX_H = 520
st.set_page_config(page_title="Demo", page_icon="🧪", layout="wide")

st.markdown(f"""
<style>
  .main .block-container {{
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }}
  .stImage img {{ max-height: {IMG_MAX_H}px; object-fit: contain; }}
  .spacer {{ height: .6rem; }}
  .muted {{ opacity: .75 }}
</style>
""", unsafe_allow_html=True)
spacer = lambda n=1: st.markdown("<div class='spacer'></div>" * n, unsafe_allow_html=True)

#----------------
# Paths and Repos
#----------------
CLASS_ORDER = ["COVID", "Non-COVID", "Normal"]
CLASS_NAMES = {i: c for i, c in enumerate(CLASS_ORDER)}

REPO_ROOT = Path(__file__).resolve().parents[2]

RESNET_DIR   = REPO_ROOT / "reports" / "resnet50_16_224_N" / "streamlit"
RESNET_CKPT  = RESNET_DIR / "finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs.pth"

DENSENET_DIR  = REPO_ROOT / "notebooks" / "Pytorch_DenseNet121_Rita" / "Results"
DENSENET_CKPT = DENSENET_DIR / "densenet121_v2.pt"

DEMO_ROOT     = REPO_ROOT / "artifacts" / "demo_images"
PRELOADED_DIR = DEMO_ROOT / "preloaded"  # contains: /ResNet, /DenseNet
SELECT_HINT   = DEMO_ROOT / "select"     # browse via file picker


# Helpers
def load_npy(path_or_buffer) -> np.ndarray:
    """Load .npy as float32, ensure 2D in [0,1]."""
    arr = np.load(path_or_buffer)
    arr = arr.astype("float32")
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.max() > 1.5:  # guard if [0,255]
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return arr

def show_gray(arr: np.ndarray, caption: str = ""):
    st.image(arr, caption=caption, clamp=True, channels="GRAY")

def list_npy(folder: Path):
    return sorted([p for p in folder.glob("*.npy") if p.is_file()])

def list_preloaded(model_name: str):
    sub = PRELOADED_DIR / ("ResNet" if model_name == "ResNet-50" else "DenseNet")
    return list_npy(sub) if sub.exists() else []

#---------------------
# Model preprocessing
#---------------------
def preprocess_resnet_from_npy(arr: np.ndarray, target_size=224) -> torch.Tensor:
    t = torch.from_numpy(arr).unsqueeze(0)  # (1,H,W)
    t = t.repeat(3, 1, 1)                   # (3,H,W)
    weights = ResNet50_Weights.DEFAULT
    mean, std = weights.transforms().mean, weights.transforms().std
    tfm = transforms.Compose([
        transforms.Resize((target_size, target_size), antialias=True),
        transforms.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        transforms.Normalize(mean=mean, std=std),
    ])
    t = tfm(t)
    return t.unsqueeze(0)                   # (1,3,224,224)

def preprocess_densenet_from_npy(arr: np.ndarray, target_size=224) -> torch.Tensor:
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    tfm = transforms.Compose([transforms.Resize((target_size, target_size), antialias=True)])
    t = tfm(t)
    t = t * 2048.0 - 1024.0
    return t  # (1,1,224,224)

#----------------------
# Cached model loaders
# ---------------------
@st.cache_resource(show_spinner=False)
def load_resnet(device: str = "cpu"):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    state = torch.load(RESNET_CKPT, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

@st.cache_resource(show_spinner=False)
def load_densenet(device: str = "cpu"):
    if not _HAS_XRV:
        raise RuntimeError("torchxrayvision not installed; DenseNet demo unavailable.")
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.op_threshs = None
    model.classifier = nn.Linear(model.classifier.in_features, 3)
    state = torch.load(DENSENET_CKPT, map_location=device)
    model.load_state_dict(state, strict=False)
    model.eval().to(device)
    return model

def predict(model, x: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    return probs

#---------------
# User Interface
#---------------
st.title("🧪 Demo — Chest X-ray Classifier (NPY)")

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Device: {device.upper()}")

#---------------
# 1) Pick model
#---------------
model_name = st.selectbox("Choose a model", ["ResNet-50", "DenseNet-121"])

# Load model + set preprocessing
with st.spinner(f"Loading {model_name}…"):
    if model_name == "ResNet-50":
        model = load_resnet(device=device)
        preprocess = preprocess_resnet_from_npy
    else:
        model = load_densenet(device=device)
        preprocess = preprocess_densenet_from_npy

#----------------
# 2) Choose image
#----------------
st.subheader("Image source")

tab_pre, tab_browse = st.tabs(["Preloaded examples", "Browse from your computer"])

chosen_arr = None

# -------- Preloaded (dropdown) --------
with tab_pre:
    files = list_preloaded(model_name)
    names = ["— none —"] + [f"{i+1}. {p.stem}" for i, p in enumerate(files)]
    pick = st.selectbox("Pick a preloaded example", names, index=0, key=f"pre_{model_name}")
    if pick != "— none —":
        idx = int(pick.split(".")[0]) - 1
        arr = load_npy(files[idx])
        chosen_arr = arr
        show_gray(arr, caption=f"Preloaded example ({model_name})")

# -------- Browse (no dropdown) --------
with tab_browse:
    up = st.file_uploader("Choose a file", type=["npy"], key=f"up_{model_name}")
    if up is not None:
        try:
            arr = load_npy(up)
            chosen_arr = arr
            show_gray(arr, caption="Uploaded .npy")
        except Exception as e:
            st.error(f"Could not read .npy: {e}")

spacer()

#--------------
# 3) Prediction
#--------------
st.subheader("Prediction")
if chosen_arr is None:
    st.info("Pick a preloaded example or browse a file to run.")
    st.stop()

x = preprocess(chosen_arr).to(device)
probs = predict(model, x)
pred_idx = int(np.argmax(probs))

st.markdown(
    f"### Predicted: **{CLASS_NAMES[pred_idx]}** "
    f"<span style='opacity:.7'>(confidence {probs[pred_idx]*100:.1f}%)</span>",
    unsafe_allow_html=True,
)
st.dataframe(
    [{"Class": CLASS_NAMES[i], "Confidence (%)": round(float(p)*100, 2)}
     for i, p in sorted(enumerate(probs), key=lambda z: -z[1])],
    hide_index=True, use_container_width=True
)
