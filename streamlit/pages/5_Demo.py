# streamlit/pages/5_Demo.py
# ------------------------------------------------------------
# Clean two-model demo (no file paths shown to users).
# - Models: ResNet-50 (TL) and DenseNet-121 (TorchXRayVision)
# - Images: upload OR pick from small curated Val samples
# - Predictions: top label + confidences table
# ------------------------------------------------------------

import os, io, glob
import numpy as np
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# torchvision for ResNet path
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# Try TorchXRayVision for DenseNet
try:
    import torchxrayvision as xrv
    _HAS_XRV = True
except Exception:
    _HAS_XRV = False

# ------------------------------------------------------------
# Configuration (internal only — not shown in UI)
# ------------------------------------------------------------
CLASS_ORDER = ['COVID', 'Non-COVID', 'Normal']
CLASS_NAMES = {i: c for i, c in enumerate(CLASS_ORDER)}

# Fixed, internal checkpoint locations (adjust if yours differ)
# (We keep these out of the UI so no paths are exposed.)
_RESNET_CKPT = os.path.join(
    "reports", "results_resnet50_output10_256",
    "resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs.pth"
)

# You said the DenseNet file is “in the folder subfolder results”.
# This path matches your earlier structure; change here if needed.
_DENSENET_CKPT = os.path.join(
    "notebooks", "Pytorch_DenseNet121_Rita", "Results", "densenet121_v2.pt"
)

# Small curated Val sample set — we quietly scan a few PNGs per class
_VAL_ROOT = os.path.join("data", "7histogram")
_VAL_FOLDERS = {
    "COVID":     os.path.join(_VAL_ROOT, "COVID",     "images", "Val"),
    "Non-COVID": os.path.join(_VAL_ROOT, "Non-COVID", "images", "Val"),
    "Normal":    os.path.join(_VAL_ROOT, "Normal",    "images", "Val"),
}
_VAL_GLOB = "*.png"
_MAX_SAMPLES_PER_CLASS = 5  # keep the dropdown short

# ------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------
def _pil_to_np01(pil_img: Image.Image) -> np.ndarray:
    """Grayscale float32 array in [0,1] (H,W)."""
    img_gray = pil_img.convert("L")
    arr = np.asarray(img_gray).astype("float32")
    if arr.max() > 1.0:
        arr /= 255.0
    return arr

# --- ResNet preprocessing (3ch, ImageNet mean/std, 224x224)
def _resnet_build_transform(size=224):
    w = ResNet50_Weights.DEFAULT
    mean_vals = w.transforms().mean
    std_vals  = w.transforms().std
    def _clip01(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0)
    return transforms.Compose([
        transforms.Resize((size, size), antialias=True),
        transforms.Lambda(_clip01),
        transforms.Normalize(mean=mean_vals, std=std_vals),
    ])

def _resnet_pil_to_input(pil_img: Image.Image) -> torch.Tensor:
    """(3,H,W) float32 in [0,1] before normalization."""
    arr01 = _pil_to_np01(pil_img)
    x = torch.from_numpy(arr01).unsqueeze(0)  # (1,H,W)
    x = x.repeat(3, 1, 1)                     # (3,H,W)
    return x

# --- DenseNet (TorchXRayVision) preprocessing (1ch, 224x224, [0,1]→[-1024,1024])
def _densenet_build_transform(size=224):
    def _resize(x: torch.Tensor) -> torch.Tensor:
        return transforms.functional.resize(x, [size, size], antialias=True)
    def _to_window(x: torch.Tensor) -> torch.Tensor:
        return x * 2048.0 - 1024.0
    def _clip01(x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, 0.0, 1.0)
    return transforms.Compose([
        transforms.Lambda(_clip01),
        transforms.Lambda(_resize),
        transforms.Lambda(_to_window),
    ])

def _densenet_pil_to_input(pil_img: Image.Image) -> torch.Tensor:
    """(1,H,W) float32 in [0,1] before windowing."""
    arr01 = _pil_to_np01(pil_img)
    x = torch.from_numpy(arr01).unsqueeze(0)  # (1,H,W)
    return x

@st.cache_resource(show_spinner=False)
def _load_resnet(device: str = "cpu"):
    if not os.path.isfile(_RESNET_CKPT):
        raise FileNotFoundError("ResNet checkpoint not found at the internal location.")
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    state = torch.load(_RESNET_CKPT, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

@st.cache_resource(show_spinner=False)
def _load_densenet(device: str = "cpu"):
    if not _HAS_XRV:
        raise RuntimeError("DenseNet requires torchxrayvision. Install with: pip install torchxrayvision")
    if not os.path.isfile(_DENSENET_CKPT):
        raise FileNotFoundError("DenseNet checkpoint not found at the internal location.")
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.op_threshs = None
    model.classifier = nn.Linear(model.classifier.in_features, 3)
    state = torch.load(_DENSENET_CKPT, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

def _predict(model, x: torch.Tensor, device: str):
    """x: single image AFTER its model-specific transform (C,224,224)."""
    with torch.no_grad():
        logits = model(x.unsqueeze(0).to(device))  # (1,3)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    top3 = probs.argsort()[-3:][::-1]
    return probs, top3

@st.cache_data(show_spinner=False)
def _curated_val_options():
    """Return dropdown choices like 'COVID #1', mapping to file paths (kept internal)."""
    out = []
    for cls in ["COVID", "Non-COVID", "Normal"]:
        folder = _VAL_FOLDERS.get(cls, "")
        paths = sorted(glob.glob(os.path.join(folder, _VAL_GLOB)))[:_MAX_SAMPLES_PER_CLASS]
        for i, p in enumerate(paths, start=1):
            out.append((f"{cls} #{i}", p))
    return out  # list of (label, path)

# ------------------------------------------------------------
# Page config & light CSS (match other pages)
# ------------------------------------------------------------
st.set_page_config(page_title="Demo", page_icon="🧪", layout="wide")
st.markdown("""
<style>
  .main .block-container {
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }
  .stImage img { max-height: 640px; object-fit: contain; }
  .spacer { height: 0.6rem; }
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

# ------------------------------------------------------------
# UI
# ------------------------------------------------------------
st.header("🧪 Demo — Chest X-ray Classifier")
device = "cuda" if torch.cuda.is_available() else "cpu"
st.caption(f"Device: **{device.upper()}**")

# 1) Model selector (no paths shown)
st.subheader("1) Choose a model")
model_name = st.selectbox("Model", ["ResNet-50 (transfer learning)", "DenseNet-121 (XRayVision)"], index=0)

# Load the chosen model + preprocessing quietly
with st.spinner("Loading model…"):
    if model_name.startswith("ResNet"):
        model = _load_resnet(device=device)
        preprocess = _resnet_build_transform(224)
        to_input = _resnet_pil_to_input
        st.caption("Preprocessing: grayscale → 3-channel, resize 224×224, normalize with ImageNet mean/std.")
    else:
        model = _load_densenet(device=device)
        preprocess = _densenet_build_transform(224)
        to_input = _densenet_pil_to_input
        st.caption("Preprocessing: grayscale (1-channel), resize 224×224, map [0,1] → [-1024,1024].")

st.divider()

# 2) Image picker: upload OR curated dropdown (no paths shown)
st.subheader("2) Pick an image")

c1, c2 = st.columns(2)
with c1:
    up = st.file_uploader("Upload a chest X-ray (PNG/JPG)", type=["png", "jpg", "jpeg"])
    pil_up = Image.open(io.BytesIO(up.read())) if up else None
    if pil_up:
        st.image(pil_up, caption="Uploaded image", use_container_width=True)

with c2:
    options = _curated_val_options()
    labels = ["— none —"] + [lbl for (lbl, _) in options]
    sel = st.selectbox("…or choose a curated Val example:", labels, index=0)
    pil_val = None
    if sel != "— none —":
        path = dict(options).get(sel, None)  # internal
        if path and os.path.isfile(path):
            pil_val = Image.open(path)
            st.image(pil_val, caption=f"Selected example: {sel}", use_container_width=True)

img = pil_up or pil_val
if img is None:
    st.info("Upload an image or choose a curated example to run inference.")
    st.stop()

# 3) Predict
st.divider()
st.subheader("3) Prediction")

x0 = to_input(img)        # (C,H,W) before normalization/windowing
x  = preprocess(x0)       # (C,224,224) ready

probs, top3 = _predict(model, x, device=device)
pred_idx = int(np.argmax(probs))

st.markdown(
    f"### Predicted: **{CLASS_NAMES[pred_idx]}** "
    f"<span style='opacity:.7'>(confidence {probs[pred_idx]*100:.1f}%)</span>",
    unsafe_allow_html=True,
)
st.dataframe(
    [{"Class": CLASS_NAMES[i], "Confidence": round(float(probs[i])*100, 2)} for i in top3],
    hide_index=True, use_container_width=True
)

# Optional debug hidden behind expander
with st.expander("🔧 Debug (tensor stats)"):
    st.write({
        "shape": tuple(x.shape),
        "per_channel_mean": [float(x[c].mean()) for c in range(x.shape[0])],
        "per_channel_std":  [float(x[c].std())  for c in range(x.shape[0])],
        "min": float(x.min()), "max": float(x.max())
    })
