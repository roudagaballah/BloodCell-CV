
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

def list_images(split: str, data_root=DATA_ROOT) -> list[Path]:
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")
    
    folder = Path(data_root) / "images" / split
    
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMG_EXTS
    )


def label_path_for(img_path: Path, data_root=DATA_ROOT) -> Path:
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

def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    
    return img


def load_yolo_labels(txt_path: Path) -> np.ndarray:
    """
    Load YOLO labels from a text file.  
    Returns a numpy array of shape (N, 5) where N is the number of labels.  
    Each row contains: [class_id, x_center, y_center, width, height]  
    If the file does not exist, returns an empty array of shape (0, 5).  
    """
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


# ==================================================
# 5. Find an image containing a specific class
# ==================================================

def find_image_with_class(split: str, class_id: int, data_root: Path = DATA_ROOT) -> Path | None:
    for img_path in list_images(split, data_root):
        label_path = label_path_for(img_path, data_root)
        labels = load_yolo_labels(label_path)
        
        if (labels[:, 0] == class_id).any():
            return img_path
    
    return None