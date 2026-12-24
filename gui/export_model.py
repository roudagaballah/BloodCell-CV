"""Train and export the classifier exactly as notebook 05 does (XGBoost).

Run from the project root (dataset at data/raw/TXL-PBC/):

    python gui/export_model.py                      # uses existing feature CSVs if present
    python gui/export_model.py --rebuild            # rebuild feature CSVs first
    python gui/export_model.py --project-artifacts  # also write models/model.joblib + scaler.joblib
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import date

from core.bootstrap import project_root
from core.model import META_FILE, MODEL_FILE

# Values copied from notebooks/05_Training_and_Evaluation.ipynb
XGB_PARAMS = dict(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42, eval_metric="mlogloss")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--project-artifacts", action="store_true")
    parser.add_argument("--skip-detection", action="store_true", help="skip the end-to-end test-set evaluation")
    args = parser.parse_args()

    root = project_root()
    import numpy as np
    import pandas as pd
    import sklearn
    import xgboost
    from config.params import MODEL_CLASS_NAMES
    from config.paths import FEATURE_CSV_BY_SPLIT, IMAGES_DIR
    from src.evaluation import classification_metrics
    from src.features_extraction import feature_columns

    missing = [p for p in FEATURE_CSV_BY_SPLIT.values() if not p.is_file()]
    if args.rebuild or missing:
        if not IMAGES_DIR.is_dir():
            sys.exit(
                f"Cannot export: feature CSVs are missing and the dataset was not found at {IMAGES_DIR.parent}.\n"
                "Download TXL-PBC (https://github.com/lugan113/TXL-PBC_Dataset) and copy its TXL-PBC folder to data/raw/."
            )
        print("Building feature tables (this can take 15+ minutes)...")
        subprocess.run([sys.executable, str(root / "scripts" / "build_features.py")], check=True, cwd=root)

    columns = feature_columns()
    frames = {split: pd.read_csv(path) for split, path in FEATURE_CSV_BY_SPLIT.items()}
    model = xgboost.XGBClassifier(**XGB_PARAMS)
    model.fit(frames["train"][columns], frames["train"]["class_id"])

    metrics = {
        split: classification_metrics(frames[split]["class_id"], model.predict(frames[split][columns]))
        for split in ("val", "test")
    }
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_FILE)
    meta = {
        "model_name": "XGBoost (200 trees, depth 6)",
        "exported": date.today().isoformat(),
        "feature_columns": columns,
        "class_names": list(MODEL_CLASS_NAMES),
        "params": XGB_PARAMS,
        "rows": {split: int(len(frame)) for split, frame in frames.items()},
        "versions": {
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "candidate_metrics": metrics,
        "detection_test": None,
    }
    META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.project_artifacts:
        import joblib
        from config.paths import MODEL_PATH, SCALER_PATH
        from sklearn.preprocessing import FunctionTransformer

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        # Notebook 05 applies no scaling; this is an identity transform for scripts/evaluate.py.
        joblib.dump(FunctionTransformer().fit(np.zeros((1, len(columns)))), SCALER_PATH)
        print(f"Saved {MODEL_PATH} and {SCALER_PATH}")

    if not args.skip_detection and IMAGES_DIR.is_dir():
        print("Scoring the whole pipeline against every ground-truth box of the test split...")
        meta["detection_test"] = evaluate_end_to_end()
        META_FILE.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    for split, result in metrics.items():
        print(f"{split}: candidate accuracy {result['accuracy']:.4f}, macro F1 {result['macro_avg']['f1']:.4f}")
    print(f"Saved {MODEL_FILE}")


def evaluate_end_to_end() -> dict:
    """Run scripts/evaluate.py's detection scoring with the GUI's inference path."""
    import importlib.util

    from core.imaging import png_bytes, to_rgb
    from core.model import load_model
    from core.pipeline import analyze

    root = project_root()
    spec = importlib.util.spec_from_file_location("_bloodcell_evaluate", root / "scripts" / "evaluate.py")
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    load_model.cache_clear()

    def detect(image_bgr):
        return analyze(png_bytes(to_rgb(image_bgr))).detections

    return evaluate.evaluate_detection(detect, "test")


if __name__ == "__main__":
    main()
