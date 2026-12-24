"""Decode uploads safely and draw annotations in the brand palette."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from .palette import CLASS_PALETTE

MIN_SIDE = 64
MAX_PIXELS = 25_000_000


class InvalidImageError(ValueError):
    """The upload cannot be analyzed; the message is safe to show to users."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode bytes to BGR the same way ``cv2.imread`` did for training data."""
    if not data:
        raise InvalidImageError("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as probe:  # header only: check size first
            width, height = probe.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise InvalidImageError("This file is not a readable image (PNG, JPEG, BMP or WebP).") from None
    if width * height > MAX_PIXELS:
        raise InvalidImageError(f"The image is too large ({width}×{height}). Use one under 25 megapixels.")
    if min(width, height) < MIN_SIDE:
        raise InvalidImageError(f"The image is too small ({width}×{height}). Each side needs at least {MIN_SIDE} px.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InvalidImageError("The image appears to be damaged and could not be decoded.")
    return image


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i : i + 2], 16) for i in (1, 3, 5))


def _canvas(image_rgb: np.ndarray, min_long: int = 900, max_long: int = 1600):
    """Upscale small images (or shrink huge ones) so boxes and labels stay legible."""
    long_side = max(image_rgb.shape[:2])
    scale = min(max(long_side, min_long), max_long) / long_side
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=interpolation), scale


def draw_candidates(image_rgb: np.ndarray, boxes) -> np.ndarray:
    """All candidate boxes before classification."""
    canvas, scale = _canvas(image_rgb)
    thickness = max(1, round(max(canvas.shape[:2]) / 500))
    for box in boxes:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), thickness + 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _rgb("#B95768"), thickness)
    return canvas


def draw_cells(image_rgb: np.ndarray, detections, show_labels: bool = True) -> np.ndarray:
    """Classified cells with numbered, class-colored labels."""
    canvas, scale = _canvas(image_rgb)
    thickness = max(2, round(max(canvas.shape[:2]) / 400))
    font_scale = max(canvas.shape[:2]) / 2100
    for det in detections:
        color = _rgb(CLASS_PALETTE[det["class_name"]])
        x1, y1, x2, y2 = (int(round(v * scale)) for v in det["box"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), thickness + 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if not show_labels:
            continue
        name = "PLT" if det["class_name"] == "Platelet" else det["class_name"]
        text = f"{det['id']} {name}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        lx = max(0, min(x1, canvas.shape[1] - tw - 8))
        ly = y1 - th - 8 if y1 - th - 8 >= 0 else y1
        cv2.rectangle(canvas, (lx, ly), (lx + tw + 8, ly + th + 8), color, -1)
        cv2.putText(canvas, text, (lx + 4, ly + th + 3), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def png_bytes(image_rgb: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image_rgb).save(buffer, format="PNG")
    return buffer.getvalue()
