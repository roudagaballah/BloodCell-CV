"""Image -> shared detector -> Analysis for the UI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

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
    from src.preprocess import inverse_transform_boxes

    return inverse_transform_boxes([box], transform, width, height)[0].tolist()


def analyze(data: bytes, filename: str = "image") -> Analysis:
    """Analyze one uploaded image with the shared project detector."""
    start = time.perf_counter()
    project_root()
    model, meta = load_model()
    image = decode_image(data)

    from src.detector import BloodCellDetector

    details = BloodCellDetector(model=model).detect_with_details(image)
    height, width = image.shape[:2]
    detections = [dict(detection) for detection in details.detections]
    detections.sort(key=lambda d: (round(d["box"][1] / max(height, 1) * 8), d["box"][0]))
    for index, det in enumerate(detections, 1):
        det["id"] = index

    return Analysis(
        filename=filename,
        created=datetime.now(),
        original=to_rgb(image),
        processed=to_rgb(details.processed),
        mask=details.mask,
        candidate_boxes=details.candidate_boxes,
        detections=detections,
        background_count=details.background_count,
        duplicate_count=details.duplicate_count,
        seconds=time.perf_counter() - start,
        model_name=meta["model_name"],
    )
