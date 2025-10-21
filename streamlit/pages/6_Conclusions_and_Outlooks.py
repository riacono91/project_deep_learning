# streamlit/pages/6_Conclusions_and_Outlooks.py
# ------------------------------------------------------------
# Conclusions & Outlooks
# ------------------------------------------------------------

from pathlib import Path
import streamlit as st

#-------------------
# Page Configuration
#-------------------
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

#--- image path
REPO_ROOT = Path(__file__).resolve().parents[2]
NEXT_STEP_IMG = REPO_ROOT / "reports" / "resnet50_21_all" / "streamlit" / "concept_for_next_step_SR_20251017.png"

#--------
# Header
#-------
st.header("Conclusions & Outlooks")
spacer()

#--------------
# Key takeaways
#--------------
st.subheader("Key takeaways")
st.markdown(
    """
- **Preprocessing is important**: outlier removal + mask-cropping + normalization + histogram alignment stabilized training and evaluation.  
- **Classical models** showed limited to no separation → **deep  learning** is the right direction.   
- **Explainability** (Grad-CAM / HiResCAM / SHAP) suggests focus on lung fields, but requires **clinical review** for safe interpretation.
"""
)
spacer()

#------------
# Limitations
#------------
st.subheader("Limitations")
st.markdown(
    """
- Chest X-ray findings can be **subtle and overlapping** (COVID vs other pneumonias).  
- Potential **shifts and misalignments** across devices/institutions despite histogram alignment.
- Current training used **224 x 224** inputs; **higher resolution** training with more computational power should capture finer clinical details.    
"""
)
spacer()

#-------------------------
# Proposed clinician study
#-------------------------
st.subheader("Proposed clinician-focused study")
st.markdown(
    """
A clinician-oriented workflow to **visualize and compare** model-relevant regions across **COVID / Non-COVID / Normal** on **hi-res** X-rays.
"""
)
if NEXT_STEP_IMG.exists():
    st.image(str(NEXT_STEP_IMG), caption="Concept for the next step: clinician-focused, hi-res SHAP mapping & review", use_container_width=True)
else:
    st.error(f"Missing concept image: {NEXT_STEP_IMG}")

spacer()
