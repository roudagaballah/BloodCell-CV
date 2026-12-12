"""Build per-candidate feature tables for the TXL-PBC dataset.

Run from any directory with::

    python scripts/build_features.py

The script preprocesses each image, detects candidate regions, extracts
hand-crafted features, and labels each candidate with the class of its best
IoU-matching annotation (or Background when no annotation meets the threshold).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

# A script launched as ``python scripts/build_features.py`` puts ``scripts/``
# on sys.path. Add the repository root so the project's ``src`` and ``config``
# packages are importable regardless of the caller's working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.params import (  # noqa: E402
    BACKGROUND_CLASS_NAME,
    BACKGROUND_ID,
    CLASS_NAMES,
    LBP_POINTS,
    LBP_RADIUS,
)
from config.paths import (  # noqa: E402
    FEATURE_CSV_BY_SPLIT,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SPLITS,
)
from src.candidate_detection import detect_candidates  # noqa: E402
from src.data import (  # noqa: E402
    label_path_for,
    list_images,
    load_yolo_labels,
    read_image,
    yolo_to_xyxy,
)
from src.features_extraction import (  # noqa: E402
    extract_color_features,
    extract_geometrical_features,
    extract_glcm_features,
    extract_hog_features,
    extract_lbp_features,
)
from src.preprocess import preprocess_image, transform_boxes  # noqa: E402


# Every output split uses the same fields and order. Feature columns are
# generated from the extraction functions' stable names, including HOG's
# fixed-length descriptor.
METADATA_COLUMNS = (
    "image_id",
    "candidate_x",
    "candidate_y",
    "candidate_width",
    "candidate_height",
    "matched_iou",
    "class_id",
    "class_name",
)

IOU_MATCH_THRESHOLD = 0.5


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Return IoU for two boxes in ``(x1, y1, x2, y2)`` format."""
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)

    intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = intersection_width * intersection_height

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0.0 else 0.0


def match_candidate_to_label(
    candidate_box: Sequence[float],
    gt_classes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = IOU_MATCH_THRESHOLD,
) -> tuple[int, str, float]:
    """Match an ``xyxy`` candidate to its highest-IoU ground-truth box.

    A candidate is assigned Background if its best IoU is below the threshold
    or if the image has no annotations. The returned IoU is the best observed
    value, including for Background candidates.
    """
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1.")

    gt_classes = np.asarray(gt_classes, dtype=int).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    if len(gt_classes) != len(gt_boxes):
        raise ValueError("gt_classes and gt_boxes must have the same length.")

    best_iou = 0.0
    best_class_id: int | None = None
    for class_id, gt_box in zip(gt_classes, gt_boxes):
        overlap = compute_iou(candidate_box, gt_box)
        if overlap > best_iou:
            best_iou = overlap
            best_class_id = int(class_id)

    if best_class_id is None or best_iou < iou_threshold:
        return BACKGROUND_ID, BACKGROUND_CLASS_NAME, best_iou

    if best_class_id not in CLASS_NAMES:
        raise ValueError(f"Unknown ground-truth class ID: {best_class_id}")
    return best_class_id, CLASS_NAMES[best_class_id], best_iou


def feature_columns() -> list[str]:
    """Return the stable output feature names without processing dataset data."""
    geometry_names = [
        "Area",
        "Perimeter",
        "Circularity",
        "Aspect_Ratio",
        "Solidity",
        "Extent",
    ]
    glcm_names = [
        "GLCM_Contrast",
        "GLCM_Dissimilarity",
        "GLCM_Homogeneity",
        "GLCM_Energy",
        "GLCM_Correlation",
    ]
    lbp_names = [f"LBP_{index}" for index in range(LBP_POINTS + 2)]
    color_names = [
        "Red_Mean",
        "Red_Std",
        "Green_Mean",
        "Green_Std",
        "Blue_Mean",
        "Blue_Std",
    ]

    # Keep HOG's output dimension tied to the implementation rather than
    # duplicating its resize and cell parameters here.
    hog_names = list(extract_hog_features(np.zeros((64, 64, 3), dtype=np.uint8)))
    return geometry_names + glcm_names + lbp_names + color_names + hog_names


def extract_candidate_features(
    image: np.ndarray,
    binary_mask: np.ndarray,
    candidate: Sequence[int],
) -> dict[str, float]:
    """Extract the configured features for one ``(x, y, w, h, area)`` box."""
    x, y, width, height, pixel_area = map(int, candidate)
    image_height, image_width = image.shape[:2]

    x1 = max(0, min(x, image_width))
    y1 = max(0, min(y, image_height))
    x2 = max(x1, min(x + width, image_width))
    y2 = max(y1, min(y + height, image_height))
    crop = image[y1:y2, x1:x2]
    mask_crop = binary_mask[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError(f"Candidate has an empty image crop: {candidate}")

    contours, _ = cv2.findContours(
        mask_crop.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        contour = max(contours, key=cv2.contourArea)
        geometry = extract_geometrical_features(contour)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
    else:
        # Degenerate masks are unlikely, but a box contour gives valid,
        # deterministic geometry instead of dropping the candidate.
        contour = np.array(
            [[[0, 0]], [[crop.shape[1] - 1, 0]],
             [[crop.shape[1] - 1, crop.shape[0] - 1]],
             [[0, crop.shape[0] - 1]]],
            dtype=np.int32,
        )
        geometry = extract_geometrical_features(contour)
        hull_area = cv2.contourArea(contour)

    geometry["Area"] = float(pixel_area)
    contour_area = cv2.contourArea(contour)
    geometry["Solidity"] = contour_area / hull_area if hull_area > 0 else 0.0
    geometry["Extent"] = (
        float(geometry["Area"]) / (crop.shape[0] * crop.shape[1])
        if crop.shape[0] and crop.shape[1]
        else 0.0
    )

    features: dict[str, float] = {}
    features.update(geometry)
    features.update(extract_glcm_features(crop))
    features.update(
        extract_lbp_features(crop, radius=LBP_RADIUS, n_points=LBP_POINTS)
    )
    features.update(extract_color_features(crop))
    features.update(extract_hog_features(crop))
    return features


def make_feature_row(
    image_id: str,
    image: np.ndarray,
    binary_mask: np.ndarray,
    candidate: Sequence[int],
    gt_classes: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float,
) -> dict[str, object]:
    """Build one CSV row containing metadata, features, and the class label."""
    x, y, width, height, _area = map(int, candidate)
    candidate_box = (x, y, x + width, y + height)
    class_id, class_name, matched_iou = match_candidate_to_label(
        candidate_box, gt_classes, gt_boxes, iou_threshold
    )

    row: dict[str, object] = {
        "image_id": image_id,
        "candidate_x": x,
        "candidate_y": y,
        "candidate_width": width,
        "candidate_height": height,
        "matched_iou": matched_iou,
        "class_id": class_id,
        "class_name": class_name,
    }
    row.update(extract_candidate_features(image, binary_mask, candidate))
    return row


def _process_image(
    image_path: Path,
    data_root: Path,
    iou_threshold: float,
) -> tuple[list[dict[str, object]], int]:
    """Process an image and return feature rows and candidate count."""
    image = read_image(image_path)
    processed, transform = preprocess_image(image)
    detection = detect_candidates(processed)

    labels = load_yolo_labels(label_path_for(image_path, data_root))
    gt_classes, gt_boxes = yolo_to_xyxy(labels, image.shape[1], image.shape[0])
    gt_boxes = transform_boxes(gt_boxes, transform, target=processed.shape[0])

    rows = [
        make_feature_row(
            image_id=image_path.name,
            image=processed,
            binary_mask=detection["inverted_binary"],
            candidate=candidate,
            gt_classes=gt_classes,
            gt_boxes=gt_boxes,
            iou_threshold=iou_threshold,
        )
        for candidate in detection["candidates"]
    ]
    return rows, len(detection["candidates"])


def build_split_features(
    split: str,
    data_root: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    iou_threshold: float = IOU_MATCH_THRESHOLD,
) -> Path:
    """Build one split's CSV, replacing it only after a successful full pass."""
    if split not in SPLITS:
        raise ValueError(f"Invalid split {split!r}; expected one of {SPLITS}.")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1.")

    data_root = Path(data_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / FEATURE_CSV_BY_SPLIT[split].name
    fieldnames = list(METADATA_COLUMNS) + feature_columns()

    image_paths = list_images(split, data_root)
    candidate_count = 0
    # Use a temporary file so a failed run does not leave a truncated CSV.
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=output_dir,
        prefix=f".{output_path.stem}_",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
        writer = csv.DictWriter(temporary_file, fieldnames=fieldnames)
        writer.writeheader()
        try:
            for image_path in image_paths:
                rows, image_candidate_count = _process_image(
                    image_path, data_root, iou_threshold
                )
                for row in rows:
                    writer.writerow(row)
                candidate_count += image_candidate_count
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    temporary_path.replace(output_path)
    print(
        f"{split}: processed {len(image_paths)} images, "
        f"wrote {candidate_count} candidates to {output_path}"
    )
    return output_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build feature CSVs for the TXL-PBC train/val/test splits."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=RAW_DATA_DIR,
        help=f"Dataset root containing images/ and labels/ (default: {RAW_DATA_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help=f"Directory for generated CSVs (default: {PROCESSED_DATA_DIR}).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=list(SPLITS),
        help="Dataset splits to build (default: train val test).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=IOU_MATCH_THRESHOLD,
        help=f"Minimum candidate/annotation IoU for a class match (default: {IOU_MATCH_THRESHOLD}).",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.iou_threshold) or not 0.0 <= args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be a finite number between 0 and 1")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    """CLI entry point."""
    args = _parse_args(argv)
    for split in args.splits:
        build_split_features(
            split=split,
            data_root=args.data_root,
            output_dir=args.output_dir,
            iou_threshold=args.iou_threshold,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
