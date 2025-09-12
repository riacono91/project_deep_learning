# Page 3 — Modeling & Results
# Purpose: publish small, precomputed outputs (experiments table + curves).

import streamlit as st
from pathlib import Path
from utils import artifacts_dir, load_csv, list_files

st.set_page_config(page_title="Modeling & Results", page_icon="🧪", layout="wide")
st.title("🧪 Modeling & Results")

st.write("We trained models offline and publish a tiny summary here (table + plots).")

arti = artifacts_dir()

# ----- Experiments table -----
st.subheader("Experiments (summary table)")
exp = load_csv(str(arti / "experiments.csv"))   # columns: run_id, model, preproc, val_f1, test_f1, notes, etc.
if exp is not None:
    st.dataframe(exp, use_container_width=True)
else:
    st.info("Add `artifacts/experiments.csv` to populate this table.")

# ----- Curves (PR/ROC) -----
st.subheader("Key curves")
curve_imgs = list_files(str(arti / "curves" / "*.png"))
if curve_imgs:
    cols = st.columns(2)
    for i, p in enumerate(curve_imgs[:4]):  # show up to 4
        with cols[i % 2]:
            st.image(p, caption=Path(p).name, use_container_width=True)
else:
    st.info("Export a couple of small PNGs to `artifacts/curves/` (e.g., PR/ROC plots).")

# ----- Calibration (optional) -----
st.subheader("Calibration (optional)")
calib_imgs = list_files(str(arti / "calibration" / "*.png"))
if calib_imgs:
    st.image(calib_imgs[0], caption=Path(calib_imgs[0]).name, use_container_width=True)
else:
    st.info("Add a reliability plot PNG to `artifacts/calibration/` if you have one.")