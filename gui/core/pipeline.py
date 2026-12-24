"""Image -> preprocessing -> candidates -> features -> classifier -> NMS."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import features
from .bootstrap import project_root
from .imaging import decode_image, to_rgb
from .model import load_model
from .palette import CLASS_ORDER


@dataclass
class Analysis:
    filename: str
    created: datetime
    original: np.ndarray          # RGB
    processed: np.ndarray         # RGB, 256x256 model input
    mask: np.ndarray              # foreground mask from candidate detection
    candidate_boxes: list         # original-image xyxy, all candidates
    detections: list = field(default_factory=list)
    background_count: int = 0
    duplicate_count: int = 0
    seconds: float = 0.0
    model_name: str = ""

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_boxes)

    @property
    def counts(self) -> dict[str, int]:
        return {name: sum(d["class_name"] == name for d in self.detections) for name in CLASS_ORDER}

    @property
    def percentages(self) -> dict[str, float]:
        total = len(self.detections)
        return {name: (100.0 * n / total if total else 0.0) for name, n in self.counts.items()}

    def rows(self) -> list[dict]:
        return [
            {
                "Cell": d["id"],
                "Class": d["class_name"],
                "Model score": round(d["confidence"], 3),
                "X": int(round(d["box"][0])),
                "Y": int(round(d["box"][1])),
                "Width": int(round(d["box"][2] - d["box"][0])),
                "Height": int(round(d["box"][3] - d["box"][1])),
            }
            for d in self.detections
        ]


def to_original(box, transform, width: int, height: int) -> list[float]:
    """Invert ``resize_with_padding`` for one xyxy box, clipped to the image."""
    sx, sy, x_off, y_off = transform
    x1, y1, x2, y2 = box
    return [
        float(np.clip((x1 - x_off) / sx, 0, width)),
        float(np.clip((y1 - y_off) / sy, 0, height)),
        float(np.clip((x2 - x_off) / sx, 0, width)),
        float(np.clip((y2 - y_off) / sy, 0, height)),
    ]


def analyze(data: bytes, filename: str = "image") -> Analysis:
    """Analyze one uploaded image with the trained classifier."""
    start = time.perf_counter()
    project_root()
    model, meta = load_model()
    image = decode_image(data)

    from config.params import BACKGROUND_ID, MODEL_CLASS_ID_TO_NAME
    from src.detector import postprocess_detections
    from src.features_extraction import feature_columns

    rows, processed, transform, detection = features.extract_rows(image)
    height, width = image.shape[:2]
    boxes = [
        (r.candidate_x, r.candidate_y, r.candidate_x + r.candidate_width, r.candidate_y + r.candidate_height)
        for r in rows.itertuples()
    ]

    raw = []
    background = 0
    if boxes:
        probabilities = model.predict_proba(rows[feature_columns()].astype(float))
        for box, probs in zip(boxes, probabilities):
            class_id = int(model.classes_[int(np.argmax(probs))])
            if class_id == BACKGROUND_ID:
                background += 1
            raw.append({"class_id": class_id, "confidence": float(np.max(probs)), "box": box})

    kept = postprocess_detections(raw)  # drops Background, class-aware NMS
    detections = []
    for det in kept:
        original_box = to_original(det["box"], transform, width, height)
        if original_box[2] - original_box[0] < 1 or original_box[3] - original_box[1] < 1:
            continue  # lies entirely in the padding
        detections.append({**det, "class_name": MODEL_CLASS_ID_TO_NAME[det["class_id"]], "box": original_box})
    detections.sort(key=lambda d: (round(d["box"][1] / max(height, 1) * 8), d["box"][0]))
    for index, det in enumerate(detections, 1):
        det["id"] = index

    return Analysis(
        filename=filename,
        created=datetime.now(),
        original=to_rgb(image),
        processed=to_rgb(processed),
        mask=detection["inverted_binary"],
        candidate_boxes=[to_original(b, transform, width, height) for b in boxes],
        detections=detections,
        background_count=background,
        duplicate_count=len(raw) - background - len(detections),
        seconds=time.perf_counter() - start,
        model_name=meta["model_name"],
    )
