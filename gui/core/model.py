"""Load the exported XGBoost classifier (portable native JSON format)."""

from __future__ import annotations

import json
from functools import lru_cache

from .bootstrap import GUI_DIR, project_root

MODEL_FILE = GUI_DIR / "models" / "bloodcell_xgboost.json"
META_FILE = GUI_DIR / "models" / "bloodcell_model_meta.json"


class ModelUnavailableError(RuntimeError):
    """No usable trained model was found."""


@lru_cache(maxsize=1)
def load_model():
    """Return ``(classifier, metadata)`` after checking they match the project."""
    if not MODEL_FILE.is_file() or not META_FILE.is_file():
        raise ModelUnavailableError(
            "The trained model has not been exported yet. From the project folder run: "
            "python gui/export_model.py"
        )
    project_root()
    from config.params import MODEL_CLASS_NAMES
    from src.features_extraction import feature_columns
    from xgboost import XGBClassifier

    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    if meta["feature_columns"] != feature_columns() or meta["class_names"] != list(MODEL_CLASS_NAMES):
        raise ModelUnavailableError(
            "The saved model no longer matches the project's features or classes. "
            "Re-export it with: python gui/export_model.py"
        )
    model = XGBClassifier()
    model.load_model(MODEL_FILE)
    return model, meta
