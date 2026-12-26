import cv2
import numpy as np
import math

import config.params as cfg

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern
)


def extract_geometrical_features(contour):
    if contour is None or not isinstance(contour, np.ndarray) or len(contour) < 3:
        return {
            "Area": 0.0,
            "Perimeter": 0.0,
            "Circularity": 0.0,
            "Aspect_Ratio": 0.0,
            "Solidity": 0.0,
            "Extent": 0.0,
        }
        
    area = float(cv2.contourArea(contour))
    perimeter = cv2.arcLength(contour, True)
    
    if perimeter > 0:
        circularity = (4 * math.pi * area) / (perimeter ** 2)
    else:
        circularity = 0
    
    x, y, width, height = cv2.boundingRect(contour)
    
    if height > 0:
        aspect_ratio = width / height
    else:
        aspect_ratio = 0
    
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0.0 else 0.0
    bounding_box_area = width * height
    extent = area / bounding_box_area if bounding_box_area > 0 else 0.0
    
    return {
        "Area": area,
        "Perimeter": perimeter,
        "Circularity": circularity,
        "Aspect_Ratio": aspect_ratio,
        "Solidity": solidity,
        "Extent": extent,
    }


def extract_largest_contour(mask, min_area=0.0):
    if not isinstance(mask, np.ndarray):
        raise TypeError("Mask must be a NumPy array.")
    if mask.ndim != 2:
        raise ValueError("Mask must be a two-dimensional NumPy array.")
    
    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None
    
    valid_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]
    if not valid_contours:
        return None
    
    return max(valid_contours, key=cv2.contourArea)


def extract_glcm_features(cell_image, config=cfg.FEATURE_EXTRACTION):
    if len(cell_image.shape) == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell_image.copy()
    
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    
    glcm = graycomatrix(
        gray,
        distances=list(config.glcm_distances),
        angles=config.glcm_angles,
        levels=config.glcm_levels,
        symmetric=True,
        normed=True
    )
    
    contrast = graycoprops(glcm, 'contrast').mean()
    dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
    homogeneity = graycoprops(glcm, 'homogeneity').mean()
    energy = graycoprops(glcm, 'energy').mean()
    correlation = graycoprops(glcm, 'correlation').mean()
    
    return {
        "GLCM_Contrast": contrast,
        "GLCM_Dissimilarity": dissimilarity,
        "GLCM_Homogeneity": homogeneity,
        "GLCM_Energy": energy,
        "GLCM_Correlation": correlation
    }


def extract_lbp_features(
    cell_image,
    radius=None,
    n_points=None,
    config=cfg.FEATURE_EXTRACTION,
):
    if radius is None:
        radius = config.lbp_radius
    if n_points is None:
        n_points = config.lbp_points
    
    if len(cell_image.shape) == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell_image.copy()
    
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    
    lbp = local_binary_pattern(
        gray,
        n_points,
        radius,
        method='uniform'
    )
    
    n_bins = n_points + 2
    
    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins)
    )
    
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-7)
    
    features = {}
    
    for i, value in enumerate(hist):
        features[f"LBP_{i}"] = value
        
    return features


def extract_color_features(cell_image):
    if len(cell_image.shape) == 2:
        cell_image = cv2.cvtColor(
            cell_image,
            cv2.COLOR_GRAY2BGR
        )
    
    blue, green, red = cv2.split(cell_image)
    
    return {
        "Red_Mean": np.mean(red),
        "Red_Std": np.std(red),
        
        "Green_Mean": np.mean(green),
        "Green_Std": np.std(green),\
        
        "Blue_Mean": np.mean(blue),
        "Blue_Std": np.std(blue)
    }


def extract_candidate_features(
    processed,
    mask,
    x,
    y,
    width,
    height,
    config=cfg.FEATURE_EXTRACTION,
):
    crop = processed[y:y + height, x:x + width]
    mask_crop = mask[y:y + height, x:x + width]
    contour = extract_largest_contour(mask_crop)
    if contour is None:
        return None

    features = extract_geometrical_features(contour)
    features.update(extract_glcm_features(crop))
    features.update(
        extract_lbp_features(crop, radius=config.lbp_radius)
    )
    features.update(extract_color_features(crop))
    return features


def feature_columns(config=cfg.FEATURE_EXTRACTION):
    return [
        "Area", "Perimeter", "Circularity", "Aspect_Ratio", "Solidity", "Extent",
        "GLCM_Contrast", "GLCM_Dissimilarity", "GLCM_Homogeneity",
        "GLCM_Energy", "GLCM_Correlation",
        *(f"LBP_{index}" for index in range(config.lbp_points + 2)),
        "Red_Mean", "Red_Std", "Green_Mean", "Green_Std", "Blue_Mean", "Blue_Std",
    ]
