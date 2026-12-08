
"""Dataset helpers for TXL-PBC."""

from pathlib import Path

import cv2
import numpy as np


# ==================================================
# 1. Dataset paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "TXL-PBC"

IMG_EXTS = {".png", ".jpg", ".jpeg"}
SPLITS = ("train", "val", "test")


# ==================================================
# 2. List images and find label files
# ==================================================

def list_images(split, data_root=DATA_ROOT):
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")

    folder = Path(data_root) / "images" / split

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMG_EXTS
    )


def label_path_for(img_path, data_root=DATA_ROOT):
    img_path = Path(img_path)

    return (
        Path(data_root)
        / "labels"
        / img_path.parent.name
        / f"{img_path.stem}.txt"
    )


# ==================================================
# 3. Read images and YOLO labels
# ==================================================

def read_image(path):
    img = cv2.imread(str(path))

    if img is None:
        raise ValueError(f"Could not read image: {path}")

    return img


def load_yolo_labels(txt_path):
    txt_path = Path(txt_path)

    if not txt_path.exists():
        return np.zeros((0, 5))

    rows = []

    for line in txt_path.read_text().splitlines():

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(f"Invalid YOLO label: {line}")

        rows.append([float(v) for v in values])

    return np.array(rows, dtype=float).reshape(-1, 5)


# ==================================================
# 4. Convert YOLO boxes to pixel coordinates
# ==================================================

def yolo_to_xyxy(labels, width, height):
    labels = np.asarray(labels, dtype=float).reshape(-1, 5)

    cls = labels[:, 0].astype(int)

    cx = labels[:, 1] * width
    cy = labels[:, 2] * height

    bw = labels[:, 3] * width
    bh = labels[:, 4] * height

    boxes = np.stack([
        cx - bw / 2,
        cy - bh / 2,
        cx + bw / 2,
        cy + bh / 2
    ], axis=1)

    return cls, boxes


# ==================================================
# 5. Find an image containing a specific class
# ==================================================

def find_image_with_class(split, class_id, data_root=DATA_ROOT):

    for img_path in list_images(split, data_root):

        label_path = label_path_for(img_path, data_root)
        labels = load_yolo_labels(label_path)

        if (labels[:, 0] == class_id).any():
            return img_path

    return None
