# this will be for safe loading of the JSON/CSV/images, caching, repository based paths
# We will fill this so pages can read artifacts without crashing if files are missing

## install first the necessary packages:

from pathlib import Path
from typing import Any, Dict, List, Optional
import json, glob
import pandas as pd
from PIL import Image
import streamlit as st

# ---------------- Small file cache helpers --------------------
@st.cache_data(show_spinner = False)
def load_json(path: str) -> Optional[Dict[str, Any]]:
    """
    Load a small JSON artifact. Returns None if path doesn't exist or is unreadible.
    We deliberately have an exception for a demo so pages can show an info message instead of crashing.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

@st.cache_data(show_spinner = False)
def load_csv(path: str) -> Optional[pd.DataFrame]:
    """
    Load a small CSV artifact into a DataFrame.
    Returns None if missing/unreadable.
    """
    try:
        return pd.read_csv(path)
    except Exception:
        return None
    
@st.cache_data(show_spinner = False)
def list_files(pattern: str) -> List[str]:
    """
    List files using a glibal pattern (e.g., 'artifacts/curves/*.png').
    Returns a sorted list.
    Returns [] if none found.
    """
    return sorted(glob.glob(pattern, recursive = True))

@st.cache_data(show_spinner=False)
def load_image(path: str) -> Optional[Image.Image] :
    """
    Load an image with Pillow and force RGB so Streamlit can display it.
    Returns None if missing/unreadable.
    """
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


# -------------------- relative paths -------------------

def repo_root() -> Path:
    """
    Resolve the repository root (one level above this folder 'streamlit')
    Assumes you run streamlit run streamlit/app.py
    """
    return Path(__file__).resolve().parents[1]

def artifacts_dir() -> Path:
    """
    Location of small precomputed files (JSON/CSV/PNG) that the app will read.
    We keep big datasets out of Git, and keep only tiny artifacts here.
    """
    return repo_root() / "artifacts"
