"""Drawing helpers for model detections."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import cv2
import numpy as np

from config.params import CLASS_COLORS, MODEL_CLASS_ID_TO_NAME, NMS_IOU_THRESHOLD
from src.detector import postprocess_detections


def _hex_to_bgr(color: str) -> tuple[int, int, int]:
    """Convert a ``#RRGGBB`` config color to OpenCV's BGR order."""
    value = color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected a #RRGGBB color, received {color!r}.")
    red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    return blue, green, red


def draw_detections(
    image: np.ndarray,
    detections: Iterable[Mapping[str, Any]],
    *,
    confidence_threshold: float = 0.0,
    iou_threshold: float = NMS_IOU_THRESHOLD,
) -> np.ndarray:
    """Draw filtered cell detections on a BGR image.

    Background predictions are discarded and same-class duplicates are
    suppressed before drawing. Detection boxes use pixel ``xyxy`` coordinates.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a three-channel BGR image.")

    output = image.copy()
    height, width = output.shape[:2]
    filtered = postprocess_detections(
        detections,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
    )

    for detection in filtered:
        class_id = int(detection["class_id"])
        class_name = MODEL_CLASS_ID_TO_NAME[class_id]
        x1, y1, x2, y2 = (int(round(float(value))) for value in detection["box"])
        x1 = min(max(x1, 0), width - 1)
        y1 = min(max(y1, 0), height - 1)
        x2 = min(max(x2, 0), width - 1)
        y2 = min(max(y2, 0), height - 1)
        if x2 <= x1 or y2 <= y1:
            continue

        color = _hex_to_bgr(CLASS_COLORS[class_name])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        label = f"{class_name} {float(detection['confidence']):.2f}"
        text_y = max(y1 - 6, 14)
        cv2.putText(
            output,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    return output
