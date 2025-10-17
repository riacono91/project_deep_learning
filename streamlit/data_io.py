# streamlit/data_io.py
from pathlib import Path
import json
import pandas as pd

def repo_root() -> Path:
    """Return the repository root (folder above 'streamlit/')."""
    return Path(__file__).resolve().parents[1]

def artifacts_dir() -> Path:
    """Small, committed outputs the app reads (plots/json/images)."""
    return repo_root() / "artifacts"

def load_json(path) -> dict | None:
    """Read JSON safely; return None if missing/broken."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None

def load_csv(path) -> pd.DataFrame | None:
    """Read CSV safely; return None if missing/broken."""
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def list_pngs(folder: Path, prefix: str | None = None) -> list[Path]:
    """List PNGs in a folder; optionally filter by prefix (e.g., 'overview_')."""
    folder = Path(folder)
    if not folder.exists():
        return []
    pattern = f"{prefix}*.png" if prefix else "*.png"
    return sorted(folder.glob(pattern))
