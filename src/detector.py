"""Post-process model detections before they are displayed."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any

import numpy as np

from config.params import (
    BACKGROUND_CLASS_NAME,
    CLASS_NAMES,
    MODEL_CLASS_ID_TO_NAME,
    MODEL_CLASS_IDS,
    NMS_IOU_THRESHOLD,
)


def _validate_threshold(name: str, value: float) -> float:
    """Validate and normalize a probability or IoU threshold."""
    if not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number between 0 and 1.")
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _detection_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Return IoU for two boxes in ``(x1, y1, x2, y2)`` format."""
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
    iou_threshold: float = NMS_IOU_THRESHOLD,
) -> list[dict[str, Any]]:
    """Drop Background predictions and apply class-aware NMS.

    Each input detection must contain ``class_id``, ``confidence``, and
    ``box``. Boxes use pixel coordinates in ``(x1, y1, x2, y2)`` format.
    Other fields are preserved. Results are sorted by descending confidence.
    Overlapping boxes suppress each other only when they have the same class.
    """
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

        # Background is a training-only class, never a displayed cell.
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
