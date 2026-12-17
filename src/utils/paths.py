"""
Absolute project paths, independent of the working directory from which the app is launched.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
COVERS_DIR = DATA_DIR / "covers"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
LOGS_DIR = PROJECT_ROOT / "logs"
CALIBRATION_FILE = PROJECT_ROOT / "calibration.npy"
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "config" / "config.py"


def resolve_project_path(path) -> Path:
    """Resolve a relative path against the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p
