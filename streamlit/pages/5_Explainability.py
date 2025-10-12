# Page 4 — Explainability
# Purpose: show a small grid of Grad-CAM overlays (exported offline).

import streamlit as st
from pathlib import Path
from utils import artifacts_dir, list_files, load_image

st.set_page_config(page_title="Explainability", page_icon="🩻", layout="wide")
st.title("🩻 Explainability (Grad-CAM)")

st.write("A curated set of overlay images illustrates where the model focuses (ideally, within lungs).")

arti = artifacts_dir()
overlay_paths = list_files(str(arti / "gradcam" / "*.png"))

if overlay_paths:
    cols = st.columns(3)
    for i, p in enumerate(overlay_paths[:12]):
        with cols[i % 3]:
            img = load_image(p)
            if img:
                st.image(img, caption=Path(p).name, use_container_width=True)
else:
    st.info("Place 6–12 overlay PNGs in `artifacts/gradcam/` to populate this gallery.")
