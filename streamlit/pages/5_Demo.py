# streamlit/pages/5_Demo.py  (standalone, no sklearn needed)
import os, io, glob
import numpy as np
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# ---- CONFIG ----
CLASS_ORDER = ['COVID', 'Non-COVID', 'Normal']
CLASS_NAMES = {i: c for i, c in enumerate(CLASS_ORDER)}
MODEL_DIR = os.path.join("reports", "results_resnet50_output10_256")
DEFAULT_CHECKPOINT = "resnet50_orig_layer4_retrained_on_Train_data_batchsize_32_BESTMODEL_after_37_epochs.pth"

VAL_ROOT = os.path.join("data", "7histogram")
VAL_EXAMPLES = {
    "COVID (Val sample)": os.path.join(VAL_ROOT, "COVID", "images", "Val"),
    "Non-COVID (Val sample)": os.path.join(VAL_ROOT, "Non-COVID", "images", "Val"),
    "Normal (Val sample)": os.path.join(VAL_ROOT, "Normal", "images", "Val"),
}
VAL_GLOB_PATTERN = "*.png"

# ---- Minimal equivalents of your utils ----
def clip_to_one(img: torch.Tensor) -> torch.Tensor:
    return torch.clamp(img, 0.0, 1.0)

def get_preprocessing_transforms(target_size=224, augment=False, mean_vals=None, std_vals=None):
    weights = ResNet50_Weights.DEFAULT
    mean_vals = mean_vals or weights.transforms().mean
    std_vals = std_vals or weights.transforms().std
    t = []
    if augment:
        # not used in inference, kept for parity
        t.extend([
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.Lambda(clip_to_one),
            transforms.RandomAffine(degrees=10, translate=(0.05,0.05), scale=(0.95,1.05), fill=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    t.extend([
        transforms.Resize((target_size, target_size), antialias=True),
        transforms.Lambda(clip_to_one),
        transforms.Normalize(mean=mean_vals, std=std_vals),
    ])
    return transforms.Compose(t)

# ---- Helpers ----
@st.cache_resource(show_spinner=False)
def load_model(ckpt_path: str, device: str = "cpu"):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    return model

def build_inference_transform(size=224):
    w = ResNet50_Weights.DEFAULT
    return get_preprocessing_transforms(target_size=size, augment=False,
                                        mean_vals=w.transforms().mean,
                                        std_vals=w.transforms().std)

def to_tensor_3ch_from_pil(pil_img: Image.Image) -> torch.Tensor:
    img_gray = pil_img.convert("L")
    arr = np.asarray(img_gray).astype("float32")
    if arr.max() > 1.0:
        arr /= 255.0
    t = torch.from_numpy(arr).unsqueeze(0)      # (1,H,W)
    t = t.repeat(3, 1, 1)                       # (3,H,W)
    return t

def run_inference(model, transform, pil_img, device):
    x = to_tensor_3ch_from_pil(pil_img)
    x = transform(x).unsqueeze(0).to(device)    # (1,3,224,224)
    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    top3 = probs.argsort()[-3:][::-1]
    return probs, top3

def list_checkpoints(model_dir: str):
    return [f for f in os.listdir(model_dir) if f.lower().endswith(".pth")] if os.path.isdir(model_dir) else []

def pick_val_example():
    choices = []
    for label, folder in VAL_EXAMPLES.items():
        if os.path.isdir(folder):
            cands = glob.glob(os.path.join(folder, VAL_GLOB_PATTERN))
            if cands:
                choices.append((label, sorted(cands)[0]))
    if not choices:
        return None, None
    labels = ["— none —"] + [c[0] for c in choices]
    sel = st.selectbox("Or test a known Val image (sanity check):", labels, index=0)
    if sel == "— none —":
        return None, None
    return sel, dict(choices)[sel]

# ---- UI ----
st.title("🧪 Demo — Chest X-ray Classifier")
st.caption("Fine-tuned **ResNet50** with the exact training preprocessing (224×224, grayscale→3-ch, ImageNet mean/std).")

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.success(f"Device: {device.upper()}")

st.subheader("1) Model checkpoint")
ckpts = list_checkpoints(MODEL_DIR)
default_ckpt = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT in ckpts else (ckpts[0] if ckpts else "")
colA, colB = st.columns([3,2])
with colA:
    if ckpts:
        name = st.selectbox("Choose a checkpoint:", ckpts, index=ckpts.index(default_ckpt) if default_ckpt in ckpts else 0)
        ckpt_path = os.path.join(MODEL_DIR, name)
    else:
        ckpt_path = st.text_input("Path to .pth checkpoint", value="")
with colB:
    st.markdown("**Class map:**")
    st.write({i:c for i,c in enumerate(CLASS_ORDER)})

if not ckpt_path or not os.path.isfile(ckpt_path):
    st.warning("Select a valid `.pth` file to continue.")
    st.stop()

with st.spinner("Loading model…"):
    model = load_model(ckpt_path, device=device)
transform = build_inference_transform(224)

st.divider()
st.subheader("2) Pick an image")
left, right = st.columns(2)
with left:
    up = st.file_uploader("Upload a chest X-ray (PNG/JPG)", type=["png","jpg","jpeg"])
    pil_up = Image.open(io.BytesIO(up.read())) if up else None
    if pil_up: st.image(pil_up, caption="Uploaded image", use_container_width=True)
with right:
    val_label, val_path = pick_val_example()
    pil_val = Image.open(val_path) if val_path else None
    if pil_val: st.image(pil_val, caption=f"Val example: {val_label}", use_container_width=True)

img = pil_up or pil_val
if img is None:
    st.info("Upload an image or pick a Val sample to run inference.")
    st.stop()

st.divider()
st.subheader("3) Prediction")
probs, top3 = run_inference(model, transform, img, device)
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

with st.expander("🔧 Debug: transformed tensor stats"):
    x = to_tensor_3ch_from_pil(img)
    x = transform(x)
    st.write({
        "per_channel_mean": [float(x[c].mean()) for c in range(3)],
        "per_channel_std":  [float(x[c].std())  for c in range(3)],
    })
