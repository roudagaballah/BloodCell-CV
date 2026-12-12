import cv2
import numpy as np

from config.params import (
    THRESHOLD_VALUE,
    MORPH_KERNEL_SIZE,
    MORPH_KERNEL_SHAPE,
    MIN_AREA,
    NMS_IOU_THRESHOLD,
)


def apply_nms(candidates, iou_threshold=NMS_IOU_THRESHOLD):
    """Removes overlapping candidate bounding boxes.
    
    Args:
        candidates: Candidate boxes in ``(x, y, width, height, area)`` format.
        iou_threshold: Minimum intersection-over-union threshold used for
            suppressing overlapping boxes.
            
    Returns:
        A list of retained candidate tuples in ``(x, y, width, height,
        area)`` format.
    """
    if not candidates:
        return []
    
    boxes = [
        [x, y, x + w, y + h]
        for x, y, w, h, area in candidates
    ]
    
    scores = [
        float(area)
        for x, y, w, h, area in candidates
    ]
    
    indices = cv2.dnn.NMSBoxes(
        boxes,
        scores,
        score_threshold=0.0,
        nms_threshold=iou_threshold
    )
    
    if len(indices) == 0:
        return []
    
    indices = np.array(indices).flatten()
    
    return [candidates[i] for i in indices]


def detect_candidates(processed_img:np.ndarray) -> dict:
    """Detects candidate objects in a preprocessed BGR image.
    
    Args:
        processed_img: Preprocessed three-channel BGR image with uint8 dtype.
        
    Returns:
        A dictionary containing:
        
        * ``"binary"``: Binary image after thresholding and morphology.
        * ``"inverted_binary"``: Inverted binary image used for component
          detection.
        * ``"candidates"``: Non-overlapping boxes in ``(x, y, width,
          height, area)`` format.
    
    Raises:
        TypeError: If ``processed_img`` is not a NumPy array.
        ValueError: If ``processed_img`` does not have uint8 dtype or a
            three-channel BGR shape.
    """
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
    
    _, binary = cv2.threshold(
        gray,
        0, # THRESHOLD_VALUE,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    
    if MORPH_KERNEL_SHAPE == "ellipse":
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            MORPH_KERNEL_SIZE
        )
    else:
        kernel = np.ones(
            MORPH_KERNEL_SIZE,
            dtype=np.uint8
        )
    
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )
    
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )
    
    inverted_binary = cv2.bitwise_not(binary)
    
    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            inverted_binary,
            connectivity=8
        )
    )
    
    candidates = []
    
    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        
        if area >= MIN_AREA:
            candidates.append(
                (int(x), int(y), int(w), int(h), int(area))
            )
    
    candidates = apply_nms(candidates)
    
    return {
        "binary": binary,
        "inverted_binary": inverted_binary,
        "candidates": candidates
    }