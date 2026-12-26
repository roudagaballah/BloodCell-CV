from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config.params as cfg
import config.paths as paths
from config.params import (
    BACKGROUND_CLASS_NAME,
    BACKGROUND_ID,
    CLASS_NAMES,
    MODEL_CLASS_ID_TO_NAME,
    MODEL_CLASS_IDS,
)
from src.candidate_detection import detect_candidates
from src.features_extraction import extract_candidate_features, feature_columns
from src.preprocess import inverse_transform_boxes, preprocess_image


def load_artifacts(model_path: Path | str | None = None) -> Any:
    path = Path(model_path) if model_path is not None else paths.MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run scripts/train_model.py first."
        )
    return joblib.load(path)


def _validate_threshold(name: str, value: float) -> float:
    if not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number between 0 and 1.")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _detection_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = float(area_a + area_b - intersection)
    return intersection / union if union > 0.0 else 0.0


def postprocess_detections(
    detections: Iterable[Mapping[str, Any]],
    *,
    confidence_threshold: float = 0.0,
    iou_threshold: float = cfg.CANDIDATE_DETECTION.nms_iou_threshold,
) -> list[dict[str, Any]]:
    confidence_threshold = _validate_threshold(
        "confidence_threshold", confidence_threshold
    )
    iou_threshold = _validate_threshold("iou_threshold", iou_threshold)
    background_id = MODEL_CLASS_IDS[BACKGROUND_CLASS_NAME]
    
    candidates: list[tuple[int, dict[str, Any], np.ndarray, int, float]] = []
    for input_index, detection in enumerate(detections):
        if not isinstance(detection, Mapping):
            raise TypeError("Each detection must be a mapping.")
        missing = {"class_id", "confidence", "box"} - detection.keys()
        if missing:
            raise ValueError(
                f"Detection is missing required fields: {sorted(missing)}"
            )
            
        try:
            class_id = int(detection["class_id"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("class_id must be a configured integer ID.") from exc
        if class_id != detection["class_id"] or class_id not in MODEL_CLASS_ID_TO_NAME:
            raise ValueError(f"Unknown class_id: {detection['class_id']!r}")
        
        if class_id == background_id:
            continue
        if class_id not in CLASS_NAMES:
            raise ValueError(f"Class {class_id} is not a displayable cell class.")
        
        confidence = detection["confidence"]
        if not isinstance(confidence, Real) or not math.isfinite(float(confidence)):
            raise ValueError("confidence must be a finite number between 0 and 1.")
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1.")
        if confidence < confidence_threshold:
            continue
        
        box = np.asarray(detection["box"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("box must contain four finite xyxy coordinates.")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("box must have positive width and height.")
        
        candidates.append(
            (input_index, dict(detection), box, class_id, confidence)
        )
        
    candidates.sort(key=lambda item: (-item[4], item[0]))
    kept: list[tuple[int, dict[str, Any], np.ndarray, int, float]] = []
    for candidate in candidates:
        _, _, box, class_id, _ = candidate
        duplicate = any(
            kept_class_id == class_id
            and _detection_iou(box, kept_box) > iou_threshold
            for _, _, kept_box, kept_class_id, _ in kept
        )
        if not duplicate:
            kept.append(candidate)
            
    return [detection for _, detection, _, _, _ in kept]


@dataclass
class DetectionDetails:
    """All intermediate outputs from one inference pass."""

    processed: np.ndarray
    mask: np.ndarray
    candidate_boxes: list[list[float]]
    detections: list[dict[str, Any]]
    background_count: int = 0
    duplicate_count: int = 0


class BloodCellDetector:
    def __init__(
        self,
        model_path: Path | str | None = None,
        confidence_threshold: float = 0.0,
        iou_threshold: float = cfg.CANDIDATE_DETECTION.nms_iou_threshold,
        *,
        model: Any | None = None,
    ) -> None:
        if model is not None and model_path is not None:
            raise ValueError("Pass either model or model_path, not both.")
        self.model = model if model is not None else load_artifacts(model_path)
        self.confidence_threshold = _validate_threshold(
            "confidence_threshold", confidence_threshold
        )
        self.iou_threshold = _validate_threshold("iou_threshold", iou_threshold)

    def detect(self, image: np.ndarray) -> list[dict[str, Any]]:
        return self.detect_with_details(image).detections

    def detect_with_details(self, image: np.ndarray) -> DetectionDetails:
        processed, transform = preprocess_image(image)
        detection = detect_candidates(processed)

        rows: list[dict[str, float]] = []
        boxes: list[list[float]] = []
        for candidate in detection["candidates"]:
            x, y, width, height, _ = map(int, candidate)
            features = extract_candidate_features(
                processed,
                detection["inverted_binary"],
                x,
                y,
                width,
                height,
            )
            if features is None:
                continue
            rows.append({
                name: float(value) if np.isfinite(value) else 0.0
                for name, value in features.items()
            })
            boxes.append([float(x), float(y), float(x + width), float(y + height)])

        raw: list[dict[str, Any]] = []
        if rows:
            features_frame = pd.DataFrame(rows, columns=feature_columns())
            probabilities = self.model.predict_proba(features_frame)
            class_ids = np.asarray(self.model.classes_)[np.argmax(probabilities, axis=1)]
            confidences = np.max(probabilities, axis=1)
            raw = [
                {
                    "class_id": int(class_id),
                    "confidence": float(confidence),
                    "box": box,
                }
                for class_id, confidence, box in zip(class_ids, confidences, boxes)
            ]

        background_count = sum(
            int(item["class_id"]) == BACKGROUND_ID for item in raw
        )
        kept = postprocess_detections(
            raw,
            confidence_threshold=self.confidence_threshold,
            iou_threshold=self.iou_threshold,
        )

        height, width = image.shape[:2]
        candidate_boxes = inverse_transform_boxes(
            boxes, transform, width, height
        ).reshape(-1, 4).tolist()

        detections = []
        for detection_item in kept:
            box = inverse_transform_boxes(
                [detection_item["box"]], transform, width, height
            )[0]
            if box[2] - box[0] < 1 or box[3] - box[1] < 1:
                continue
            detections.append({
                **detection_item,
                "class_name": MODEL_CLASS_ID_TO_NAME[detection_item["class_id"]],
                "box": box.tolist(),
            })
        return DetectionDetails(
            processed=processed,
            mask=detection["inverted_binary"],
            candidate_boxes=candidate_boxes,
            detections=detections,
            background_count=int(background_count),
            duplicate_count=len(raw) - int(background_count) - len(detections),
        )
