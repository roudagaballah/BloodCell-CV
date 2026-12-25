from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.params import (
    LBP_RADIUS,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from config.paths import FEATURE_CSV_BY_SPLIT, PROCESSED_DATA_DIR, RAW_DATA_DIR, SPLITS
from src.candidate_detection import detect_candidates
from src.data import label_path_for, list_images, load_yolo_labels, read_image, yolo_to_xyxy
from src.features_extraction import (
    extract_color_features,
    extract_geometrical_features,
    extract_glcm_features,
    extract_largest_contour,
    extract_lbp_features,
    feature_columns,
)
from src.evaluation import assign_candidate_labels
from src.preprocess import preprocess_image, transform_boxes


class BuildFeatures:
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
        image_path = Path(image_path)
        
        label_path = label_path_for(image_path, self.data_root)
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")
        labels = load_yolo_labels(label_path)
        
        image = read_image(image_path)
        processed, transform = preprocess_image(image)
        detection = detect_candidates(processed)
        
        gt_classes, gt_boxes = yolo_to_xyxy(labels, image.shape[1], image.shape[0])
        gt_boxes = transform_boxes(gt_boxes, transform, target=processed.shape[0])

        candidate_mappings = []
        for candidate in detection["candidates"]:
            x, y, width, height, _ = map(int, candidate)
            candidate_box = (x, y, x + width, y + height)
            candidate_mappings.append({"box": candidate_box})

        ground_truth_mappings = [
            {"class_id": int(class_id), "box": tuple(map(float, gt_box))}
            for class_id, gt_box in zip(gt_classes, gt_boxes)
        ]
        candidate_labels = assign_candidate_labels(
            candidate_mappings,
            ground_truth_mappings,
            match_iou=self.MATCH_IOU,
            ignore_iou=self.IGNORE_IOU,
        )

        for candidate, label in zip(detection["candidates"], candidate_labels):
            x, y, width, height, _ = map(int, candidate)
            if label["status"] == "ignored":
                continue

            class_id = int(label["label"])
            class_name = str(label["label_name"])
            
            row: dict[str, object] = {
                "image_id": image_path.name,
                "candidate_x": x,
                "candidate_y": y,
                "candidate_width": width,
                "candidate_height": height,
                "matched_iou": float(label["iou"]),
                "class_id": class_id,
                "class_name": class_name,
            }
            
            crop = processed[y:y + height, x:x + width]
            mask_crop = detection["inverted_binary"][y:y + height, x:x + width]
            contour = extract_largest_contour(mask_crop)
            if contour is None:
                continue

            features = extract_geometrical_features(contour)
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
    
    def save_csv(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(self.output_path, index=False)
        print(f"Saved {self.output_path}")
        return self.output_path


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
