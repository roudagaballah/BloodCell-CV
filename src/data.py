import cv2
import numpy as np
from pathlib import Path

from config.paths import (
    RAW_DATA_DIR,
    SPLITS
)

# ==================================================
# 1. List images and find label files
# ==================================================

def list_images(split: str, data_dir=RAW_DATA_DIR) -> list[Path]:
    """Lists image files for a dataset split.
    
    Args:
        split: Dataset split name. Must be "train", "val", or "test".
        data_dir: Root directory containing the dataset images.
        
    Returns:
        Sorted paths to image files in the split.
        
    Raises:
        ValueError: If ``split`` is not a supported split.
        FileNotFoundError: If the split image directory does not exist.
    """
    if split not in SPLITS:
        raise ValueError(f"Invalid split: {split}")
    
    folder = Path(data_dir) / "images" / split
    
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    
    return sorted(folder.iterdir())


def label_path_for(img_path: Path, data_dir=RAW_DATA_DIR) -> Path:
    """Returns the YOLO label path for an image.
    
    Args:
        img_path: Path to the image file.
        data_dir: Root directory containing the dataset labels.
        
    Returns:
        Path to the corresponding label file.
    """
    img_path = Path(img_path)
    
    return (
        Path(data_dir)
        / "labels"
        / img_path.parent.name
        / f"{img_path.stem}.txt"
    )


# ==================================================
# 2. Read images and YOLO labels
# ==================================================

def read_image(path: Path) -> np.ndarray:
    """Reads an image from disk.
    
    Args:
        path: Path to the image file.
        
    Returns:
        The decoded image in BGR format.
        
    Raises:
        ValueError: If the image cannot be read.
    """
    img = cv2.imread(str(path))
    
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    
    return img


def load_yolo_labels(txt_path: Path) -> np.ndarray:
    """Loads YOLO labels from a text file.
    
    Args:
        txt_path: Path to the YOLO label file.
        
    Returns:
        Array of shape ``(N, 5)`` containing class IDs and normalized
        bounding-box coordinates as ``[class_id, x_center, y_center,
        width, height]``. Returns an empty ``(0, 5)`` array when the file
        does not exist.
        
    Raises:
        ValueError: If a label line does not contain exactly five values.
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
# 3. Convert YOLO boxes to pixel coordinates
# ==================================================

def yolo_to_xyxy(labels: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Converts normalized YOLO boxes to pixel-coordinate XYXY boxes.
    
    Args:
        labels: Array of shape ``(N, 5)`` with YOLO label rows.
        width: Image width in pixels.
        height: Image height in pixels.
        
    Returns:
        A tuple containing class IDs and boxes. The class array has shape
        ``(N,)`` and the box array has shape ``(N, 4)`` with coordinates in
        ``[x_min, y_min, x_max, y_max]`` format.
    """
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
# 4. Find an image containing a specific class
# ==================================================

def find_image_with_class(split: str, class_id: int, data_root: Path=RAW_DATA_DIR) -> Path | None:
    """Finds the first image in a split that contains a class.
    
    Args:
        split: Dataset split name. Must be "train", "val", or "test".
        class_id: Class ID to search for.
        data_dir: Root directory containing the dataset.
        
    Returns:
        Path to the first matching image, or ``None`` if no match is found.
    """
    for img_path in list_images(split, data_root):
        label_path = label_path_for(img_path, data_root)
        labels = load_yolo_labels(label_path)
        
        if (labels[:, 0] == class_id).any():
            return img_path
    return None