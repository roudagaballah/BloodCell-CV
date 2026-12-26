"""Load the classifier saved by scripts/train_model.py."""

from __future__ import annotations

import json
from functools import lru_cache

from .bootstrap import project_root


class ModelUnavailableError(RuntimeError):
    """No usable trained model was found."""


def _model_name(model) -> str:
    name = type(model).__name__
    params = model.get_params() if hasattr(model, "get_params") else {}
    if name == "XGBClassifier":
        return f"XGBoost ({params.get('n_estimators')} trees, depth {params.get('max_depth')})"
    if name == "RandomForestClassifier":
        return f"Random Forest ({params.get('n_estimators')} trees)"
    return name


@lru_cache(maxsize=1)
def load_model():
    """Return ``(classifier, metadata)`` from the project's trained model."""
    project_root()

    import config.paths as paths
    from config.params import MODEL_CLASS_NAMES
    from src.detector import load_artifacts
    from src.features_extraction import feature_columns

    model_path = paths.MODEL_PATH
    if not model_path.is_file():
        raise ModelUnavailableError(
            f"Trained model not found: {model_path}. From the project folder run: "
            "python scripts/train_model.py"
        )

    model = load_artifacts(model_path)
    columns = feature_columns()
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None and list(feature_names) != columns:
        raise ModelUnavailableError(
            "The saved model no longer matches the project's feature columns. "
            "Retrain it with: python scripts/train_model.py"
        )
    classes = getattr(model, "classes_", None)
    if classes is not None and [int(value) for value in classes] != list(range(len(MODEL_CLASS_NAMES))):
        raise ModelUnavailableError(
            "The saved model no longer matches the project's class IDs. "
            "Retrain it with: python scripts/train_model.py"
        )

    meta = {
        "model_name": _model_name(model),
        "model_path": str(model_path),
        "feature_columns": columns,
        "class_names": list(MODEL_CLASS_NAMES),
    }
    metrics_path = paths.METRICS_JSON
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = None
        if isinstance(metrics, dict) and metrics.get("split") == "test":
            classification = metrics.get("classification")
            if classification:
                meta["candidate_metrics"] = {"test": classification}
            if metrics.get("detection"):
                meta["detection_test"] = metrics["detection"]
    return model, meta
