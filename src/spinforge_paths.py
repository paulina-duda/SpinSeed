"""Locations of external simulation inputs and optional tools."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("SPINFORGE_DATA_ROOT", REPO_ROOT.parent / "data/SpinForge")).expanduser().resolve()
TOOLS_ROOT = Path(os.environ.get("SPINFORGE_TOOLS_ROOT", REPO_ROOT.parent / "tools")).expanduser().resolve()


def expand_data_paths(value):
    """Expand the explicit data-root placeholder without interpreting other strings."""
    if isinstance(value, dict):
        return {key: expand_data_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_data_paths(item) for item in value]
    if isinstance(value, str):
        return value.replace("${SPINFORGE_DATA_ROOT}", str(DATA_ROOT))
    return value
