"""Build feature CSVs from the TXL-PBC images."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.params import (
    BACKGROUND_CLASS_NAME,
    BACKGROUND_ID,
    CLASS_NAMES,
    LBP_RADIUS,
    MODEL_CLASS_IDS,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from config.paths import FEATURE_CSV_BY_SPLIT, PROCESSED_DATA_DIR, RAW_DATA_DIR, SPLITS
from src.candidate_detection import detect_candidates
from src.data import label_path_for, list_images, load_yolo_labels, read_image, yolo_to_xyxy
from src.features_extraction import (
    extract_color_features,
    extract_geometrical_features,
    extract_glcm_features,
    extract_lbp_features,
    feature_columns,
)
from src.preprocess import preprocess_image, transform_boxes


class BuildFeatures:
    """Process images into a DataFrame and save it as a CSV."""

    MATCH_IOU = 0.5
    IGNORE_IOU = 0.3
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

    def __init__(self, split: str) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.rows: list[dict[str, object]] = []
        self.columns = [*self.METADATA_COLUMNS, *feature_columns()]
        self.output_path = PROCESSED_DATA_DIR / FEATURE_CSV_BY_SPLIT[split].name
        self.data_root = RAW_DATA_DIR

    @property
    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)

    def process_image(self, image_path: Path) -> None:
        """Detect candidates, match labels, and add their feature rows."""
        image_path = Path(image_path)
        label_path = label_path_for(image_path, self.data_root)
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")

        image = read_image(image_path)
        processed, transform = preprocess_image(image)
        detection = detect_candidates(processed)
        labels = load_yolo_labels(label_path)
        gt_classes, gt_boxes = yolo_to_xyxy(labels, image.shape[1], image.shape[0])
        gt_boxes = transform_boxes(gt_boxes, transform, target=processed.shape[0])

        for class_id in gt_classes:
            if int(class_id) not in CLASS_NAMES:
                raise ValueError(f"Unknown ground-truth class ID: {class_id}")

        for candidate in detection["candidates"]:
            x, y, width, height, _ = map(int, candidate)
            candidate_box = (x, y, x + width, y + height)
            best_iou = 0.0
            best_class_id = None

            for class_id, gt_box in zip(gt_classes, gt_boxes):
                left = max(candidate_box[0], gt_box[0])
                top = max(candidate_box[1], gt_box[1])
                right = min(candidate_box[2], gt_box[2])
                bottom = min(candidate_box[3], gt_box[3])
                intersection = max(0.0, right - left) * max(0.0, bottom - top)
                candidate_area = width * height
                label_area = max(0.0, gt_box[2] - gt_box[0]) * max(
                    0.0, gt_box[3] - gt_box[1]
                )
                union = candidate_area + label_area - intersection
                iou = intersection / union if union else 0.0
                if iou > best_iou:
                    best_iou = iou
                    best_class_id = int(class_id)

            if best_class_id is not None and best_iou >= self.MATCH_IOU:
                class_id = MODEL_CLASS_IDS[CLASS_NAMES[best_class_id]]
                class_name = CLASS_NAMES[best_class_id]
            elif best_iou < self.IGNORE_IOU:
                class_id = BACKGROUND_ID
                class_name = BACKGROUND_CLASS_NAME
            else:
                continue

            row: dict[str, object] = {
                "image_id": image_path.name,
                "candidate_x": x,
                "candidate_y": y,
                "candidate_width": width,
                "candidate_height": height,
                "matched_iou": best_iou,
                "class_id": class_id,
                "class_name": class_name,
            }

            crop = processed[y:y + height, x:x + width]
            mask_crop = detection["inverted_binary"][y:y + height, x:x + width]
            contours, _ = cv2.findContours(
                mask_crop.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if contours:
                contour = max(contours, key=cv2.contourArea)
            else:
                contour = np.array(
                    [[[0, 0]], [[width - 1, 0]], [[width - 1, height - 1]], [[0, height - 1]]],
                    dtype=np.int32,
                )

            features = extract_geometrical_features(contour)
            contour_area = cv2.contourArea(contour)
            hull_area = cv2.contourArea(cv2.convexHull(contour))
            features["Area"] = float(candidate[4])
            features["Solidity"] = contour_area / hull_area if hull_area else 0.0
            features["Extent"] = float(candidate[4]) / (height * width)
            features.update(extract_glcm_features(crop))
            features.update(extract_lbp_features(crop, radius=LBP_RADIUS))
            features.update(extract_color_features(crop))
            row.update(
                {
                    name: float(value) if np.isfinite(value) else 0.0
                    for name, value in features.items()
                }
            )
            self.rows.append(row)

    def save_csv(self) -> None:
        """Save all processed image rows to the split CSV."""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(self.output_path, index=False)
        print(f"Saved {self.output_path}")


if __name__ == "__main__":
    for dataset_split in SPLITS:
        builder = BuildFeatures(dataset_split)
        for image_path in list_images(dataset_split, builder.data_root):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            ):
                builder.process_image(image_path)
        builder.save_csv()
