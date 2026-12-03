"""Central project configuration.

Keep class names, paths, and inference defaults here instead of duplicating
them across notebooks, scripts, and the Streamlit app.
"""

from pathlib import Path

# Project root: .../BloodCell-CV
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset
DATA_DIR = BASE_DIR / "data" / "TXL-PBC"
DATA_YAML = BASE_DIR / "config" / "data.yaml"

# Model and training outputs
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best.pt"
RUNS_DIR = BASE_DIR / "runs"

# Classes: IDs must match config/data.yaml
CLASS_NAMES = ("WBC", "RBC", "Platelet")
CLASS_IDS = {name: index for index, name in enumerate(CLASS_NAMES)}
CLASS_ID_TO_NAME = {index: name for index, name in enumerate(CLASS_NAMES)}

# Display colors for the Streamlit app (hex)
CLASS_COLORS = {
    "WBC": "#8E44AD",
    "RBC": "#E74C3C",
    "Platelet": "#F1C40F",
}

# Inference defaults
IMG_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50
MAX_DETECTIONS = 300

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
