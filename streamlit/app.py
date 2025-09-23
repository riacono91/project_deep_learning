# Home / entry point for the streamlit app
#Run this later with: streamlit run streamlit/app.py
# This page should show a project overview and read small snapshot info from artifacts

# -----------------------------------------
# "Project overview" — your first page.
# Shows: project objective, Kaggle dataset link(s), a large X-ray hero image,
# snapshot KPIs (from data_manifest.json), and potential applications.
# -----------------------------------------

import streamlit as st                           # Streamlit UI API
from pathlib import Path                         # Robust path handling
from data_io import artifacts_dir, load_json     # Helpers we created
from ui_helpers import inject_css, section       # Light CSS + section headers

# ------------------------------
# 1) Page-level config & CSS
# ------------------------------
st.set_page_config(
    page_title="Project Overview",   # Browser tab title
    page_icon="🩻",                  # Tab emoji
    layout="wide"                    # Use full width
)
inject_css()                         # Apply our small CSS tweaks

# ------------------------------
# 2) Optional: read snapshot KPIs
#    (If file doesn't exist yet, we'll just show dashes.)
# ------------------------------
mani = load_json(artifacts_dir() / "data_manifest.json")  # tiny JSON with snapshot info (you'll fill later)

# ------------------------------
# 3) Title + very short intro
# ------------------------------
st.title("🩻 Project overview")
st.caption("COVID-19 Chest X-Ray — data preparation → EDA → modeling → explainability → demo")

# ------------------------------
# 4) Two-column hero section:
#    - Left: Objective + Kaggle links + Applications
#    - Right: Large X-ray hero image
# ------------------------------
left, right = st.columns([1.2, 1])

with left:
    # ---- Objective ----
    section("Objective")
    st.write(
        "Building a pipeline to **analyze chest X-ray images** and explore "
        "machine learning models that can **identify COVID-19-related findings**. "
        "This includes **data preparation**, **quality checks**, **visual EDA**, "
        "**baseline modeling**, and **explainability** checks."
    )

    # ---- Data sources (Kaggle links) ----
    section("Dataset")
    # We construct Kaggle URLs from slugs so it's easy to switch later.
    kaggle_datasets = [
        ("COVID-19 Radiography Database", "tawsifurrahman/covid19-radiography-database"),
        ("COVID-QU-Ex (lung masks)", "anasmohammedtahir/covidqu")
    ]
    for name, slug in kaggle_datasets:
        url = f"https://www.kaggle.com/datasets/{slug}"     # clickable link
        st.markdown(f"- **{name}** — [{slug}]({url})")

    # ---- Potential applications ----
    section("Potential applications")
    st.markdown(
        """
        - **Triage assistance:** highlight suspicious cases for **radiologist review**.
        - **Teaching & QA:** generate **consistent visuals** (e.g., Grad-CAM) for feedback and training.
        - **Retrospective analysis:** support **case mix** / drift checks over time.
        - **Workflow prototyping:** evaluate how preprocessing and model choices affect outputs.
        """
    )
    # A small safety / scope note is a good practice for medical content
    st.caption("**Note:** This is a research/education prototype — **not** a diagnostic tool.")

with right:
    # ---- Large hero image ----
    section("Sample chest X-ray", "A representative image for the project landing page.")
    # Prefer a curated hero image in artifacts/hero; fall back gracefully if missing.
    hero_candidates = list((artifacts_dir() / "hero").glob("*.png"))
    if hero_candidates:
        # Show the first found hero image at full column width
        st.image(str(hero_candidates[0]), caption=hero_candidates[0].name, width="stretch")
    else:
        # If you haven't dropped a file yet, show a placeholder
        st.info("Add a PNG to **artifacts/hero/** (e.g., `hero_xray.png`) to display it here.")

# ------------------------------
# 5) Quick KPIs (from data_manifest.json)
#     If you run your prep and export this JSON, these will auto-fill.
# ------------------------------
st.markdown("")  # small spacing
k1, k2, k3 = st.columns(3)
with k1:
    st.metric("Data snapshot", (mani or {}).get("snapshot_id", "—"))
with k2:
    st.metric("Total images", (mani or {}).get("total_images", "—"))
with k3:
    classes = (mani or {}).get("classes", {})
    st.metric("Classes", ", ".join(classes.keys()) if classes else "—")

# ------------------------------
# 6) (Optional) add an overview/pipeline diagram later
#     Save a file like artifacts/curves/overview_pipeline.png and show it here.
# ------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
section("What this app contains", "A tour of the whole pipeline.")
st.write(
    "- **Data** — snapshot of sources, structure, and preparation choices\n"
    "- **EDA** — class balance, sizes, brightness/contrast; sample gallery\n"
    "- **Modeling** — experiments table and key curves (ROC/PR)\n"
    "- **Explainability** — Grad-CAM overlays / notes\n"
    "- **Demo** — upload an image to run a lightweight inference (later)"
)
st.markdown('</div>', unsafe_allow_html=True)
