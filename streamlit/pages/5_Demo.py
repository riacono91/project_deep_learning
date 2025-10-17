# streamlit/pages/5_Demo.py
# ------------------------------------------------------------
# Interactive demo with a two-step flow:
#  1) Pick model (ResNet-50 or DenseNet-121)
#  2) Tabs: "Preloaded samples" (per-model) OR "Upload from your files"
# Models are cached for fast inference after first load.
# ------------------------------------------------------------

import io
from pathlib import Path
from typing import List, Tuple

import numpy as np
import streamlit as st
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# Optional DenseNet via torchxrayvision
try:
    import torchxrayvision as xrv
    _HAS_XRV = True
except Exception:
    _HAS_XRV = False

# ---------------- App config & compact layout ----------------
st.set_page_config(page_title="🧪 Demo — Chest X-ray Classifier", page_icon="🧪", layout="wide")
st.markdown("""
<style>
  .main .block-container {
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }
</style>
""", unsafe_allow_html=True)

# ---------------- Constants & paths (no paths shown in UI) ----------------
CLASS_ORDER = ['COVID', 'Non-COVID', 'Normal']
CLASS_NAMES = {i: c for i, c in enumerate(CLASS_ORDER)}

REPO_ROOT = Path(__file__).resolve().parents[2]

# Expected images:
# artifacts/demo_images/preloaded/ResNet/*.png|jpg|jpeg
# artifacts/demo_images/preloaded/DenseNet/*.png|jpg|jpeg
# artifacts/demo_images/select/ResNet/*.png|jpg|jpeg
# artifacts/demo_images/select/DenseNet/*.png|jpg|jpeg
ARTIF_ROOT = REPO_ROOT / "artifacts" / "demo_images"

# Weights (kept out of the UI)
RESNET_WEIGHTS_PATH   = REPO_ROOT / "reports" / "resnet50_16_224_N" / "streamlit" / \
                        "finetune_train1_resnet50_layer4_on_Train_data_batch32_BEST_57_epochs_layer4_on_Train_data_batch32_BEST_8_epochs.pth"
DENSENET_WEIGHTS_PATH = REPO_ROOT / "notebooks" / "Pytorch_DenseNet121_Rita" / "Results" / "densenet121_v2.pt"

# ---------------- Helpers ----------------
def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])

def gather_demo_choices(model_key: str) -> List[Tuple[str, Path]]:
    """
    Build (label, path) pairs for the selected model ('ResNet' or 'DenseNet').
    Labels hide real paths.
    """
    items: List[Tuple[str, Path]] = []
    for bucket in ("preloaded", "select"):
        folder = ARTIF_ROOT / bucket / model_key
        for p in _list_images(folder):
            name = p.name
            cls_hint = next((c for c in CLASS_ORDER
                             if c.lower().replace("-", "").replace("_", "") in
                                name.lower().replace("-", "").replace("_", "")), "sample")
            label = f"{cls_hint} · {bucket} · {name}"
            items.append((label, p))
    return items

def pil_gray_01(img: Image.Image) -> np.ndarray:
    """PIL -> grayscale float32 in [0,1]."""
    g = img.convert("L")
    a = np.asarray(g).astype("float32")
    if a.max() > 1.0:
        a /= 255.0
    return a

# ---- ResNet preprocessing (3-ch + ImageNet norm) ----
def build_resnet_transform(size=224):
    w = ResNet50_Weights.DEFAULT
    return transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        transforms.Normalize(mean=w.transforms().mean, std=w.transforms().std),
    ])

def to_tensor_3ch(arr01: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr01).unsqueeze(0)  # (1,H,W)
    return t.repeat(3, 1, 1).float()          # (3,H,W)

# ---- DenseNet preprocessing (1-ch mapped to [-1024,1024]) ----
def build_densenet_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
        transforms.Lambda(lambda x: x * 2048.0 - 1024.0),
    ])

def to_tensor_1ch(arr01: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr01).unsqueeze(0).float()  # (1,H,W)

# ---------------- Cached model loaders ----------------
@st.cache_resource(show_spinner=False)
def load_resnet(device: str = "cpu"):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    state = torch.load(RESNET_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

@st.cache_resource(show_spinner=False)
def load_densenet(device: str = "cpu"):
    if not _HAS_XRV:
        raise RuntimeError("torchxrayvision is required for the DenseNet demo.")
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.op_threshs = None
    model.classifier = nn.Linear(model.classifier.in_features, 3)
    state = torch.load(DENSENET_WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

# ---------------- Inference wrappers ----------------
def predict_resnet(model, pil_img: Image.Image, device: str = "cpu"):
    arr01 = pil_gray_01(pil_img)
    x = to_tensor_3ch(arr01)
    x = build_resnet_transform(224)(x).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).cpu().numpy()[0]
    return probs

def predict_densenet(model, pil_img: Image.Image, device: str = "cpu"):
    arr01 = pil_gray_01(pil_img)
    x = to_tensor_1ch(arr01)
    x = build_densenet_transform(224)(x).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1).cpu().numpy()[0]
    return probs

# ===================== UI =====================
st.title("🧪 Demo — Chest X-ray Classifier")
st.caption("1) Choose a model • 2) Pick an image (preloaded or upload) • 3) See the prediction")

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Device: {device.upper()}")

# Step 1 — pick model
model_name = st.selectbox("Model", ["ResNet-50", "DenseNet-121"])
model_key = "ResNet" if model_name == "ResNet-50" else "DenseNet"

# Step 2 — tabs for image choice
tab_preloaded, tab_upload = st.tabs(["Preloaded samples", "Upload from your files"])

picked_img = None
picked_label = None

with tab_preloaded:
    choices = gather_demo_choices(model_key)
    labels = ["— pick a sample —"] + [c[0] for c in choices]
    chosen = st.selectbox("Choose a sample image:", labels, index=0, key=f"pre_{model_key}")
    if chosen != "— pick a sample —":
        path = dict(choices)[chosen]
        try:
            picked_img = Image.open(path)
            picked_label = chosen
            st.image(picked_img, caption=chosen, use_container_width=True)
        except Exception:
            st.error("Could not open this image.")

with tab_upload:
    upl = st.file_uploader("Upload a chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"], key=f"upl_{model_key}")
    if upl:
        try:
            picked_img = Image.open(io.BytesIO(upl.read()))
            picked_label = "Uploaded image"
            st.image(picked_img, caption=picked_label, use_container_width=True)
        except Exception:
            st.error("Could not open the uploaded file.")

# If nothing picked, stop here
if picked_img is None:
    st.info("Pick a preloaded sample or upload an image to run the prediction.")
    st.stop()

st.divider()

# Step 3 — run prediction
if model_name == "ResNet-50":
    with st.spinner("Loading ResNet-50…"):
        model = load_resnet(device=device)
    probs = predict_resnet(model, picked_img, device=device)
else:
    with st.spinner("Loading DenseNet-121…"):
        model = load_densenet(device=device)
    probs = predict_densenet(model, picked_img, device=device)

pred_idx = int(np.argmax(probs))
st.markdown(
    f"### Predicted: **{CLASS_NAMES[pred_idx]}** "
    f"<span style='opacity:.7'>(confidence {probs[pred_idx]*100:.1f}%)</span>",
    unsafe_allow_html=True,
)

top3 = probs.argsort()[-3:][::-1]
st.dataframe(
    [{"Class": CLASS_NAMES[i], "Confidence (%)": round(float(probs[i])*100, 2)} for i in top3],
    hide_index=True, use_container_width=True
)

# Optional debug
with st.expander("🔧 Debug: input tensor stats"):
    arr01 = pil_gray_01(picked_img)
    if model_name == "ResNet-50":
        t = to_tensor_3ch(arr01)
        tx = build_resnet_transform(224)(t)
        st.write({
            "shape": list(tx.shape),
            "per_channel_mean": [float(tx[c].mean()) for c in range(tx.shape[0])],
            "per_channel_std":  [float(tx[c].std())  for c in range(tx.shape[0])],
        })
    else:
        t = to_tensor_1ch(arr01)
        tx = build_densenet_transform(224)(t)
        st.write({
            "shape": list(tx.shape),
            "mean": float(tx.mean()),
            "std":  float(tx.std()),
        })
