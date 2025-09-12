
# Page 2 — Dataset EDA
# Purpose: small, precomputed stats + a tiny gallery (no heavy data loads).

import streamlit as st
import pandas as pd
from pathlib import Path
from utils import artifacts_dir, load_json, list_files, load_image

st.set_page_config(page_title="Dataset EDA", page_icon="📊", layout="wide")
st.title("📊 Dataset EDA")

st.write("Quick view of class balance, basic image stats, and a small gallery (curated samples).")

arti = artifacts_dir()
eda = load_json(str(arti / "eda_stats.json"))   # tiny JSON with stats (we seed a placeholder below)

# ----- Class balance by split -----
st.subheader("Class balance (Train / Val / Test)")
if eda and "class_balance" in eda:
    # Expect a dict like:
    # {"Train":{"COVID":80,"Non-COVID":160,"Normal":140}, "Val":{...}, "Test":{...}}
    rows = []
    for split, counts in eda["class_balance"].items():
        for cls, n in counts.items():
            rows.append({"split": split, "class": cls, "count": n})
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    st.bar_chart(df.pivot(index="class", columns="split", values="count").fillna(0))
else:
    st.info("Add `class_balance` to `artifacts/eda_stats.json` to render the chart.")

# ----- Resolution summary -----
st.subheader("Image resolution (summary)")
if eda and "resolution" in eda:
    st.json(eda["resolution"])  # e.g., {"min":"256x256","median":"512x512","max":"1024x1024"}
else:
    st.info("Add a small `resolution` summary to `artifacts/eda_stats.json`.")

# ----- Tiny gallery (curated, small images only) -----
st.subheader("Sample images")
img_paths = list_files(str(arti / "examples" / "*.*"))    # drop a few tiny JPG/PNGs here
if img_paths:
    cols = st.columns(4)
    for i, p in enumerate(img_paths[:12]):                # show up to 12
        with cols[i % 4]:
            img = load_image(p)
            if img:
                st.image(img, caption=Path(p).name, use_container_width=True)
else:
    st.info("Put a handful of small images into `artifacts/examples/` to populate this gallery.")
