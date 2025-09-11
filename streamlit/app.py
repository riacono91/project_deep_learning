# Home / entry point for the streamlit app
#Run this later with: streamlit run streamlit/app.py
# This page should show a project overview and read small snapshot info from artifacts

#------------------ page title and layout ---------------------

st.set_page_config(
    page_title = "COVID-19 Chest X-Ray Project",
    page_icon="🩻"
    layout="wide",
)

#----------------- title and intro --------------------------------

st.title("COVID-19 Chest X-Ray - Project Overview")
st.write("""
Welcome to our presentation! This app presents our pipeline:
**Data Preparation -> Dataset Statistical Visualization, etc...
         
Use this sidebar to navigate between pages. All heavy work (downloading, training) is done **offline**.
This app only loads small precomuputed artifacts for a small demo.
         """)

#--------------- Loading a tiny snapshot JSON for a quick overview -------------------

manifest_path = artifacts_dir() / "data_manifest.json"              # tiny JSON with counts and switches
manifest = load_json(str(manifest_path))                            # retruns dict or None

st.subheader("Snapshot")
c1, c2, c3 = st.columns(3)                                          # metric layout
if manifest:
    snapshot_id = manifest.get("snapshot_id", "N/A")
    total_images = manifest.get("total_iamges", "N/A")
    classes = manifest.get("classes", {})

    c1.metric("Data snapshot", snapshot_id)
    c2.metric("Total images", total_images)
    c3.metric("Classes", ",", ".join(classes.keys()) if classes else "N/A")
    st.caption("Loaded from artifacts/data_manifest.json. This makes the demo reproducible.")
else:
    st.info("Add small artifacts to popuate snapshot (we'll create a placeholder below).")

st.divider()
st.markdown("""
### What you will see
- **Data Preparation** — exact pipeline steps and switches you executed  
- **Dataset EDA** — class balance, image stats, tiny sample gallery  
- **Modeling & Results** — experiments table and key curves (precomputed)  
- **Explainability** — Grad-CAM overlays (right-reasons check)  
- **Live Demo** — upload an X-ray → see a prediction (mock for now; real model later)
""")

st.warning("No training or Kaggle downloads happen inside this app. We only visualize small artifacts saved in the repo.")