from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.params as cfg
from config.params import CLASS_NAMES
from config.paths import (
    FEATURE_CSV_BY_SPLIT,
    METRICS_JSON,
    MODEL_PATH,
    RAW_DATA_DIR,
    SCALER_PATH,
    SPLITS,
)
from src.data import label_path_for, list_images, load_yolo_labels, read_image, yolo_to_xyxy
from src.evaluation import DETECTION_IOU, classification_metrics, detection_metrics
from src.features_extraction import feature_columns
from src.preprocess import preprocess_image, transform_boxes

DetectFn = Callable[[np.ndarray], Iterable[Mapping[str, Any]]]


def load_artifacts(
    model_path: Path | str | None = None,
    scaler_path: Path | str | None = None,
) -> tuple[Any, Any]:
    model_path = Path(model_path or MODEL_PATH)
    scaler_path = Path(scaler_path or SCALER_PATH)
    for kind, path in (("Model", model_path), ("Scaler", scaler_path)):
        if not path.exists():
            raise FileNotFoundError(
                f"{kind} artifact not found: {path}. Run scripts/train_model.py first."
            )
    return joblib.load(model_path), joblib.load(scaler_path)


def evaluate_classification(
    model: Any,
    scaler: Any,
    split: str = "test",
    features_csv: Path | str | None = None,
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    csv_path = Path(features_csv or FEATURE_CSV_BY_SPLIT[split])
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {csv_path}. Run scripts/build_features.py first."
        )
        
    dataframe = pd.read_csv(csv_path)
    columns = feature_columns()
    missing = [name for name in ("class_id", *columns) if name not in dataframe.columns]
    if missing:
        raise ValueError(f"{csv_path.name} is missing columns: {missing}")
    if dataframe.empty:
        raise ValueError(f"{csv_path.name} has no rows.")
    
    features = dataframe[columns]
    if not hasattr(scaler, "feature_names_in_"):
        features = features.to_numpy()
    predictions = model.predict(scaler.transform(features))
    
    return classification_metrics(
        dataframe["class_id"].astype(int).to_numpy(),
        np.asarray(predictions).astype(int),
    )


def evaluate_detection(
    detect_fn: DetectFn,
    split: str = "test",
    data_root: Path | str | None = None,
    iou_threshold: float = DETECTION_IOU,
    box_space: str = "original",
) -> dict[str, Any]:
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if box_space not in ("original", "processed"):
        raise ValueError("box_space must be 'original' or 'processed'.")
    data_root = Path(data_root or RAW_DATA_DIR)
    
    detections: list[dict[str, Any]] = []
    ground_truths: list[dict[str, Any]] = []
    num_images = 0
    
    for image_path in list_images(split, data_root):
        if (
            not image_path.is_file()
            or image_path.suffix.lower()
            not in cfg.DATASET_BUILD.supported_extensions
        ):
            continue
        label_path = label_path_for(image_path, data_root)
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")
        
        image = read_image(image_path)
        height, width = image.shape[:2]
        gt_classes, gt_boxes = yolo_to_xyxy(load_yolo_labels(label_path), width, height)
        if box_space == "processed":
            processed, transform = preprocess_image(image)
            gt_boxes = transform_boxes(gt_boxes, transform, target=processed.shape[0])
            
        image_id = image_path.name
        for class_id, box in zip(gt_classes, gt_boxes):
            if int(class_id) not in CLASS_NAMES:
                raise ValueError(f"Unknown ground-truth class ID: {class_id}")
            ground_truths.append(
                {"image_id": image_id, "class_id": int(class_id), "box": [float(v) for v in box]}
            )
        for detection in detect_fn(image):
            detections.append({**detection, "image_id": image_id})
        num_images += 1
        
    metrics = detection_metrics(detections, ground_truths, iou_threshold=iou_threshold)
    metrics["num_images"] = num_images
    return metrics


def _load_detect_fn() -> DetectFn:
    try:
        from src.detector import BloodCellDetector
    except ImportError as exc:
        raise SystemExit(
            "--detection needs BloodCellDetector in src/detector.py, "
            "which is not implemented yet."
        ) from exc
    return BloodCellDetector().detect


def write_metrics(metrics: dict[str, Any], path: Path | str | None = None) -> Path:
    path = Path(path or METRICS_JSON)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, allow_nan=False)
        file.write("\n")
    return path


def _print_summary(metrics: dict[str, Any]) -> None:
    classification = metrics["classification"]
    print(f"Split: {metrics['split']} | samples: {classification['num_samples']}")
    print(f"Accuracy: {classification['accuracy']:.4f}")
    for name, values in classification["per_class"].items():
        print(
            f"  {name:<11} P={values['precision']:.3f} R={values['recall']:.3f} "
            f"F1={values['f1']:.3f} (n={values['support']})"
        )
    detection = metrics.get("detection")
    if detection:
        map_value = detection["mAP"]
        mean_iou = detection["mean_iou"]
        print(
            f"Detection @IoU {detection['iou_threshold']}: "
            f"mAP={'n/a' if map_value is None else format(map_value, '.4f')} | "
            f"mean IoU={'n/a' if mean_iou is None else format(mean_iou, '.4f')}"
        )


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--detection", action="store_true", help="also compute IoU/AP/mAP")
    parser.add_argument("--iou-threshold", type=float, default=DETECTION_IOU)
    parser.add_argument("--box-space", choices=("original", "processed"), default="original")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    model, scaler = load_artifacts()
    metrics: dict[str, Any] = {
        "split": args.split,
        "classification": evaluate_classification(model, scaler, args.split),
        "detection": None,
    }
    if args.detection:
        metrics["detection"] = evaluate_detection(
            _load_detect_fn(),
            args.split,
            iou_threshold=args.iou_threshold,
            box_space=args.box_space,
        )

    output = args.output
    if output is None:
        output = METRICS_JSON if args.split == "test" else METRICS_JSON.with_name(
            f"metrics_{args.split}.json"
        )
    path = write_metrics(metrics, output)
    _print_summary(metrics)
    print(f"Saved {path}")
    return metrics


if __name__ == "__main__":
    main()
