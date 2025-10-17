# streamlit/pages/6_Conclusions_and_Outlooks.py
# ------------------------------------------------------------
# Conclusions & Outlooks
# - Compact page that matches the app’s look & feel
# - Summarizes key takeaways and proposes a clinician-focused
#   next-step study using hi-res X-rays + SHAP overlays
# ------------------------------------------------------------

from pathlib import Path
import streamlit as st

# ---------- Page config & CSS (align with other pages) ----------
IMG_MAX_HEIGHT = 520

st.set_page_config(page_title="Conclusions & Outlooks", page_icon="🔭", layout="wide")
st.markdown(f"""
<style>
  .main .block-container {{
    max-width: 1100px;
    padding-top: 1rem;
    padding-bottom: 2rem;
  }}
  .stImage img {{
    max-height: {IMG_MAX_HEIGHT}px !important;
    object-fit: contain !important;
  }}
  .spacer {{ height: 0.6rem; }}
  .lead {{ margin: 0.2rem 0 0.4rem 0; font-size: 0.98rem; }}
  .pill {{
    display:inline-block; padding:.18rem .55rem; border-radius:999px;
    border:1px solid rgba(255,255,255,.25); font-size:.78rem; opacity:.9
  }}
</style>
""", unsafe_allow_html=True)

def spacer(lines: int = 1):
    st.markdown("<div class='spacer'></div>" * lines, unsafe_allow_html=True)

# ---------------- Header ----------------
st.header("Conclusions & Outlooks")
#st.caption("Where we stand today — and how to turn model insights into clinical insight.")
spacer()

# ---------------- Key takeaways ----------------
st.subheader("Key takeaways")
st.markdown(
    """
- **Preprocessing is important**: mask-cropping + normalization + histogram alignment stabilized training and evaluation.  
- **Classical models** showed limited separation → **deep  learning** is the right direction.   
- **Explainability** (Grad-CAM / HiResCAM / SHAP) suggests focus on lung fields, but requires **clinical review**.
"""
)
spacer()

# ---------------- Current limitations ----------------
st.subheader("Limitations")
st.markdown(
    """
- Chest X-ray findings can be **subtle and overlapping** (COVID vs other pneumonias).  
- Potential **shifts and misalignments** across devices/institutions despite histogram alignment.    
"""
)
spacer()

# ---------------- Proposed clinician-focused study ----------------
st.subheader("Proposed clinician-focused study")
st.markdown(
    """
**Goal:** help medical experts _see_ the discriminative cues the model uses for **COVID**, **Non-COVID**, and **Normal**.

**Protocol (compact and actionable):**
1) **Collect hi-res X-rays** for all 3 classes (≈ **10 per class** is enough to start).  
2) **Downscale** copies to the model’s input size (e.g., 256×256) while **keeping the hi-res originals**.  
3) **Run inference** with the trained models on the **downscaled** versions (exact same preprocessing as training).  
4) **Compute fine-grained SHAP** on those downscaled inputs (dense sampling / enough iterations for stable maps).  
5) **Map SHAP “star-dot” saliency** back to the **hi-res** originals: upsample masks and **draw clear overlays** (e.g., circles/contours).  
6) **Expert review**: compare the **highlighted hi-res zones****.  
"""
)
spacer()

# ---------------- Practical roadmap ----------------
#st.subheader("Practical roadmap")
#st.markdown(
#    """
#- **Phase 1 — Data & tooling**  
#  - Curate ~30 hi-res X-rays (10 per class).  
#  - Build a small script/notebook to: (a) downscale, (b) run inference, (c) compute SHAP, (d) upsample overlays.  

#- **Phase 2 — Clinical review**  
#  - Present paired **hi-res + overlay** images to radiologists.  
#  - Capture structured feedback (What’s plausible? What’s artifact? Any consistent zones?).  

#- **Phase 3 — Iterate & validate**  
# - Adjust preprocessing or training if clinicians find systematic mismatches.  
#- Expand sample size; add external-site data to test robustness.  
#"""
#)
#spacer()

# ---------------- What to build next ----------------
#st.subheader("What we’ll build next")
#st.markdown(
#    """
#- **Demo page** to switch models, pick example images, and visualize predictions (already planned).  
#- **Explainability viewer** (optional): toggle **Grad-CAM / HiResCAM / SHAP** overlays, opacity sliders, and export of **hi-res annotated** PNGs for review.  
#"""
#)
#spacer()

# ---------------- Ethics & scope ----------------
#st.subheader("Ethics & scope")
#st.markdown(
#    """
#- Research/education prototype — **not** a diagnostic device.  
#- Ensure **patient privacy**; obtain approvals for any clinician study.  
#- Treat model saliency as **supporting evidence** only; final judgment is clinical.  
#"""
#)
