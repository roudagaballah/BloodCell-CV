import cv2
import numpy as np
from pathlib import Path

import config.params as cfg
from config.paths import (
    RAW_DATA_DIR,
    SPLITS
)


def list_images(split: str, data_dir=RAW_DATA_DIR) -> list[Path]:
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")
    
    folder = Path(data_dir) / "images" / split
    
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in cfg.DATASET_BUILD.supported_extensions
    )


def label_path_for(img_path: Path, data_dir=RAW_DATA_DIR) -> Path:
    img_path = Path(img_path)
    
    return (
        Path(data_dir)
        / "labels"
        / img_path.parent.name
        / f"{img_path.stem}.txt"
    )


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    
    return img


def load_yolo_labels(txt_path: Path) -> np.ndarray:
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


def yolo_to_xyxy(labels: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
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


def find_image_with_class(split: str, class_id: int, data_root: Path=RAW_DATA_DIR) -> Path | None:
    for img_path in list_images(split, data_root):
        label_path = label_path_for(img_path, data_root)
        labels = load_yolo_labels(label_path)
        
        if (labels[:, 0] == class_id).any():
            return img_path
    return None