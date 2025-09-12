# Page 1: here we still need to decide how to structure the presentation
# accordingly we can then decide on the pages and what we want to show in each of the pages
# Just a first thought, I structured the pages so we can have an idea how we want to present

import streamlit as st
from utils import artifacts_dir, load_json

st.set_page_config(page_title="Data Preparation", page_icon="📦", layout="wide")
st.title("📦 Data Preparation")

st.write("""
We summarize the **pipeline steps** (download → unsplit → recategorize → combine → dedupe → resize/normalize → split),
plus the **final processed snapshot** we used for experiments, so others can reproduce our setup.
""")

manifest = load_json(str(artifacts_dir() / "data_manifest.json"))

with st.expander("Switches we used (from the prep script)", expanded=True):
    if manifest and "switches" in manifest:
        st.json(manifest["switches"])   # True/False map for each step
    else:
        st.info("Add a `switches` section to `artifacts/data_manifest.json` (True/False per step).")

with st.expander("Processed snapshot info", expanded=True):
    if manifest:
        st.write("**Snapshot ID:**", manifest.get("snapshot_id", "N/A"))
        st.write("**Processed root:**", manifest.get("processed_root", "N/A"))
        st.write("**Split folders:**", manifest.get("split_paths", []))
        st.write("**Counts per split/class:**")
        st.json(manifest.get("splits", {}))   # nested dict {Train:{...}, Val:{...}, Test:{...}}
    else:
        st.info("Populate `artifacts/data_manifest.json` with processed_root, split_paths, and per-split counts.")