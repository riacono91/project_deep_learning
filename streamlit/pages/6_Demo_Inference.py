# Page 5 — Live Demo (Inference)
# Purpose: upload an X-ray and see a prediction.
# For v1 this uses a MOCK predictor; later you'll load your real CPU-friendly model.

import io, time
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(page_title="Demo (Inference)", page_icon="⚙️", layout="wide")
st.title("⚙️ Live Demo (Inference)")

st.write("""
Upload a chest X-ray to see a prediction.
This demo is CPU-friendly; **no training** or large downloads happen here.
""")

# --- Controls (ready for a real model later) ---
colA, colB = st.columns(2)
with colA:
    model_choice = st.selectbox("Model", ["mock (placeholder)"], help="Swap to a real model later.")
with colB:
    use_lung_crop = st.checkbox("Use lung-cropped preprocessing (if available)", value=False)

# --- Upload widget ---
uploaded = st.file_uploader("Upload an X-ray image (PNG/JPG)", type=["png","jpg","jpeg"])

if uploaded:
    # Show uploaded image
    img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    # --- MOCK inference (replace with real model later) ---
    with st.spinner("Running inference..."):
        time.sleep(0.7)                              # tiny pause for UX
        classes = ["COVID", "Non-COVID", "Normal"]   # 3-class example
        rng = np.random.default_rng(42)
        probs = rng.random(3)                        # fake probabilities
        probs = probs / probs.sum()
        pred_idx = int(probs.argmax())
        pred_label = classes[pred_idx]
        pred_conf = float(probs[pred_idx])

    st.subheader("Prediction")
    st.metric("Predicted class", pred_label, delta=f"{pred_conf:.2%} confidence")
    st.progress(min(max(pred_conf, 0.0), 1.0))
    st.caption("This is a **mock** output; later we’ll load your exported model from `artifacts/models/`.")
else:
    st.info("Upload an image to run the demo. The real model will be wired here once exported.")
