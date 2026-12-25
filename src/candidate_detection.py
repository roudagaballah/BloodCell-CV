import cv2
import numpy as np

from config.params import (
    MORPH_KERNEL_SIZE,
    MORPH_KERNEL_SIZE_CLOSE,
    MORPH_KERNEL_SIZE_OPEN,
    MORPH_KERNEL_SHAPE,
    MIN_AREA,
    ADAPTIVE_BLOCK_SIZE,
    ADAPTIVE_C,
    MORPH_ITERATIONS,
    WATERSHED_DISTANCE_RATIO,
    WATERSHED_DILATION_ITERATIONS,
)


def apply_watershed(
    image: np.ndarray,
    binary_mask: np.ndarray,
    distance_ratio: float = WATERSHED_DISTANCE_RATIO,
    dilation_iterations: int = WATERSHED_DILATION_ITERATIONS,
) -> tuple:
    distance = cv2.distanceTransform(
        binary_mask,
        cv2.DIST_L2,
        5
    )
    
    max_distance = distance.max()
    
    if max_distance == 0:
        empty = np.zeros_like(binary_mask, dtype=np.int32)
        return empty, distance, np.zeros_like(binary_mask)
    
    _, sure_fg = cv2.threshold(
        distance,
        distance_ratio * max_distance,
        255,
        cv2.THRESH_BINARY
    )
    
    sure_fg = np.uint8(sure_fg)
    
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        MORPH_KERNEL_SIZE
    )
    
    sure_bg = cv2.dilate(
        binary_mask,
        kernel,
        iterations=dilation_iterations
    )
    
    unknown = cv2.subtract(
        sure_bg,
        sure_fg
    )
    
    num_labels, markers = cv2.connectedComponents(
        sure_fg,
        connectivity=8
    )
    
    markers = markers + 1
    markers[unknown == 255] = 0
    
    markers = cv2.watershed(
        image.copy(),
        markers
    )
    
    return markers, distance, sure_fg


def extract_candidates(markers: np.ndarray, min_area:int=MIN_AREA) -> list:
    candidates = []
    
    unique_labels = np.unique(markers)
    
    for label_id in unique_labels:
        if label_id <= 1:
            continue
        
        cell_mask = np.uint8(
            markers == label_id
        )
        
        area = cv2.countNonZero(cell_mask)
        
        if area < min_area:
            continue
        
        x, y, w, h = cv2.boundingRect(cell_mask)
        
        candidates.append(
            (int(x), int(y), int(w), int(h), int(area))
        )
        
    return candidates


def components_with_stats(binary_mask:np.ndarray, min_area:int=MIN_AREA) -> tuple:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8
    )
    
    candidates = []
    for label_id in range(1, count):
        x, y, width, height, area = stats[label_id]
        if area >= min_area:
            candidates.append(
                (int(x), int(y), int(width), int(height), int(area))
        )
    
    return candidates, labels, stats, centroids


def fill_holes(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8) * 255
    
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    
    flood = padded.copy()
    h, w = flood.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    
    holes = cv2.bitwise_not(flood)
    
    filled_padded = cv2.bitwise_or(padded, holes)
    return filled_padded[1:-1, 1:-1]


def detect_candidates(processed_img: np.ndarray) -> dict:
    if not isinstance(processed_img, np.ndarray):
        raise TypeError("processed_img must be a NumPy array.")
    
    if processed_img.dtype != np.uint8:
        raise ValueError("processed_img must have uint8 dtype.")
    
    if processed_img.ndim != 3 or processed_img.shape[2] != 3:
        raise ValueError("processed_img must be a BGR image.")
    
    gray = cv2.cvtColor(
        processed_img,
        cv2.COLOR_BGR2GRAY
    )
    
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C
    )
    
    if MORPH_KERNEL_SHAPE == "ellipse":
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            MORPH_KERNEL_SIZE_CLOSE
        )
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            MORPH_KERNEL_SIZE_OPEN
        )
    else:
        close_kernel = np.ones(
            MORPH_KERNEL_SIZE_CLOSE,
            dtype=np.uint8
        )
        open_kernel = np.ones(
            MORPH_KERNEL_SIZE_OPEN,
            dtype=np.uint8
        )
        
    inverted_binary = cv2.bitwise_not(binary)
    
    inverted_binary = cv2.morphologyEx(
        inverted_binary,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=MORPH_ITERATIONS
    )
    
    inverted_binary = cv2.morphologyEx(
        inverted_binary,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=MORPH_ITERATIONS
    )
    
    binary = cv2.bitwise_not(inverted_binary)
    
    markers, distance, sure_fg = apply_watershed(
        processed_img,
        inverted_binary
    )
    
    inverted_binary = fill_holes(inverted_binary)
    candidates, _, _, _ = components_with_stats(inverted_binary)
    
    return {
        "binary": binary,
        "inverted_binary": inverted_binary,
        "distance": distance,
        "sure_fg": sure_fg,
        "watershed_labels": markers,
        "candidates": candidates
    }
