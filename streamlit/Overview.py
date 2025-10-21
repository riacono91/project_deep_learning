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
# 2) Title + very short intro
# ------------------------------
st.title("🩻 Project overview")
st.caption("COVID-19 Chest X-Ray")

# ------------------------------
# 3) Two-column hero section:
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
    # A small note as a good practice for medical content
    st.caption("**Note:** This is a research/education prototype — **not** a diagnostic tool.")

with right:
    # ---- Large hero image (no filename displayed) ----
    section("")
    hero_dir = Path(__file__).resolve().parents[1] / "artifacts" / "hero"
    candidates = sorted(hero_dir.glob("*.png"))
    if candidates:
        st.markdown('<div class="hero">', unsafe_allow_html=True)
        st.image(str(candidates[0]), width="stretch")  # no 'caption' arg → no name under image
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Add a PNG to **artifacts/hero/** (e.g., `hero_xray.png`) to display it here.")

# ------------------------------
# 4) Contributors (new section)
# ------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
section("Contributors")
st.markdown(
    """
    - Dr. Stephen Rudzewski  
    - Rita Iacono  
    - Dr. Nizar Shayya
    """
)
st.markdown('</div>', unsafe_allow_html=True)


# -----------
# 5) Copyright & Acknowledgements (from your main script header)
# -----------
st.markdown('<div class="card">', unsafe_allow_html=True)
section("Copyright & Acknowledgements")
st.markdown(
    """
    The X-ray data and masks used here build on the following works:

    - M.E.H. **Chowdhury**, T. **Rahman**, A. **Khandakar**, R. **Mazhar**, M.A. **Kadir**, Z.B. **Mahbub**, K.R. **Islam**,  
      M.S. **Khan**, A. **Iqbal**, N. **Al-Emadi**, M.B.I. **Reaz**, M.T. **Islam** (2020).  
      *Can AI help in screening Viral and COVID-19 pneumonia?* IEEE Access, **8**, 132665-132676.

    - **Rahman**, T., **Khandakar**, A., **Qiblawey**, Y., **Tahir**, A., **Kiranyaz**, S., **Kashem**, S.B.A., **Islam**, M.T.,  
      **Maadeed**, S.A., **Zughaier**, S.M., **Khan**, M.S., **Chowdhury**, M.E. (2020).  
      *Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images.*  
      arXiv:2012.02238.
    """
)
st.markdown('</div>', unsafe_allow_html=True)