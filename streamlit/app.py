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
st.caption("COVID-19 Chest X-Ray")

# ------------------------------
# 4) Two-column hero section:
#    - Left: Objective + Kaggle links + Applications
#    - Right: Large X-ray hero image
# ------------------------------
left, right = st.columns([1.2, 1])

with left:
    # ---- Objective ----
    section("Objective")
    st.markdown(
        """
        - Build a **clean imaging pipeline** for chest X-rays  
        - Explore **baseline ML models** for COVID-19 findings  
        - Add **explainability** to support review  
        """
    )

    # ---- Data set (Kaggle links) ----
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
        - **Triage assistance:** flag suspicious cases.
        - **Retrospective analysis:** support **case mix** / drift checks over time.
        - **Workflow prototyping:** evaluate how preprocessing and model choices affect outputs.
        """
    )
    # A small safety / scope note is a good practice for medical content
    st.caption("**Note:** This is a research/education prototype — **not** a diagnostic tool.")

with right:
    # ---- Large hero image (no filename displayed) ----
    section("Sample chest X-ray")
    hero_dir = Path(__file__).resolve().parents[1] / "artifacts" / "hero"
    candidates = sorted(hero_dir.glob("*.png"))
    if candidates:
        st.markdown('<div class="hero">', unsafe_allow_html=True)
        st.image(str(candidates[0]), width="stretch")  # no 'caption' arg → no name under image
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Add a PNG to **artifacts/hero/** (e.g., `hero_xray.png`) to display it here.")

# -----------