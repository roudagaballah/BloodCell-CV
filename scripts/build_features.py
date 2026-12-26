from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.params as cfg
import config.paths as paths
import src.candidate_detection as cd
import src.data as data
import src.evaluation as ev
import src.features_extraction as fe
import src.preprocess as pp


RAW_DATA_DIR = paths.RAW_DATA_DIR
PROCESSED_DATA_DIR = paths.PROCESSED_DATA_DIR
SPLITS = paths.SPLITS


class BuildFeatures:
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

    def __init__(
        self,
        split: str,
        *,
        data_root: Path | None = None,
        processed_dir: Path | None = None,
        config: cfg.DatasetBuildParams | None = None,
    ) -> None:
        if split not in paths.SPLITS:
            raise ValueError(f"Unknown split: {split}")

        self.split = split
        self.rows: list[dict[str, object]] = []
        self.columns = [*self.METADATA_COLUMNS, *fe.feature_columns()]
        self.config = config or cfg.DATASET_BUILD
        self.data_root = Path(data_root) if data_root is not None else RAW_DATA_DIR
        output_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
        self.output_path = output_dir / paths.FEATURE_CSV_BY_SPLIT[split].name

    @property
    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)

    def process_image(self, image_path: Path) -> None:
        image_path = Path(image_path)

        label_path = data.label_path_for(image_path, self.data_root)
        if not label_path.exists():
            raise FileNotFoundError(f"Label file not found: {label_path}")
        labels = data.load_yolo_labels(label_path)

        image = data.read_image(image_path)
        processed, transform = pp.preprocess_image(image)
        detection = cd.detect_candidates(processed)

        gt_classes, gt_boxes = data.yolo_to_xyxy(labels, image.shape[1], image.shape[0])
        gt_boxes = pp.transform_boxes(
            gt_boxes,
            transform,
            target=processed.shape[0],
        )

        candidate_mappings = []
        for candidate in detection["candidates"]:
            x, y, width, height, _ = map(int, candidate)
            candidate_mappings.append({
                "box": (x, y, x + width, y + height),
            })

        ground_truth_mappings = [
            {"class_id": int(class_id), "box": tuple(map(float, gt_box))}
            for class_id, gt_box in zip(gt_classes, gt_boxes)
        ]
        candidate_labels = ev.assign_candidate_labels(
            candidate_mappings,
            ground_truth_mappings,
            match_iou=self.config.match_iou,
            ignore_iou=self.config.ignore_iou,
        )

        for candidate, label in zip(detection["candidates"], candidate_labels):
            x, y, width, height, _ = map(int, candidate)
            if label["status"] == "ignored":
                continue

            row: dict[str, object] = {
                "image_id": image_path.name,
                "candidate_x": x,
                "candidate_y": y,
                "candidate_width": width,
                "candidate_height": height,
                "matched_iou": float(label["iou"]),
                "class_id": int(label["label"]),
                "class_name": str(label["label_name"]),
            }

            features = self._extract_candidate_features(
                processed,
                detection["inverted_binary"],
                x,
                y,
                width,
                height,
            )
            if features is None:
                continue

            row.update({
                name: float(value) if np.isfinite(value) else 0.0
                for name, value in features.items()
            })
            self.rows.append(row)

    def _extract_candidate_features(
        self,
        processed: np.ndarray,
        inverted_binary: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> dict[str, object] | None:
        crop = processed[y:y + height, x:x + width]
        mask_crop = inverted_binary[y:y + height, x:x + width]
        contour = fe.extract_largest_contour(mask_crop)
        if contour is None:
            return None

        features = fe.extract_geometrical_features(contour)
        features.update(fe.extract_glcm_features(crop))
        features.update(fe.extract_lbp_features(
            crop,
            radius=cfg.FEATURE_EXTRACTION.lbp_radius,
        ))
        features.update(fe.extract_color_features(crop))
        return features

    def save_csv(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe.to_csv(self.output_path, index=False)
        print(f"Saved {self.output_path}")
        return self.output_path


def build_split(split: str) -> Path:
    builder = BuildFeatures(split)
    for image_path in data.list_images(split, builder.data_root):
        if (
            image_path.is_file()
            and image_path.suffix.lower() in cfg.DATASET_BUILD.supported_extensions
        ):
            builder.process_image(image_path)
    return builder.save_csv()


def build_all_splits() -> list[Path]:
    return [build_split(split) for split in paths.SPLITS]


if __name__ == "__main__":
    build_all_splits()
