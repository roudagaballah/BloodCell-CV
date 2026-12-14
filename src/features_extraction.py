import cv2
import numpy as np
import math

from config.params import LBP_POINTS

from skimage.feature import (
    graycomatrix,
    graycoprops,
    local_binary_pattern,
    hog
)


# =====================================================
# 1. Geometrical Features
# =====================================================

def extract_geometrical_features(contour):
    """
    Extract geometrical features from a cell contour.

    Features:
    - Area
    - Perimeter
    - Circularity
    - Aspect Ratio
    """

    area = cv2.contourArea(contour)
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

    return {
        "Area": area,
        "Perimeter": perimeter,
        "Circularity": circularity,
        "Aspect_Ratio": aspect_ratio
    }


# =====================================================
# 2. GLCM Texture Features
# =====================================================

def extract_glcm_features(cell_image):
    """
    Extract texture features using Gray-Level Co-occurrence Matrix.

    Features:
    - Contrast
    - Dissimilarity
    - Homogeneity
    - Energy
    - Correlation
    """

    if len(cell_image.shape) == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell_image.copy()

    gray = np.clip(gray, 0, 255).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=256,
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


# =====================================================
# 3. LBP Texture Features
# =====================================================

def extract_lbp_features(cell_image, radius=1, n_points=8):
    """
    Extract texture features using Local Binary Pattern.
    Returns a normalized LBP histogram.
    """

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


# =====================================================
# 4. Color Features
# =====================================================

def extract_color_features(cell_image):
    """
    Extract color features from the cell image.

    Features:
    - Mean of Red, Green, Blue channels
    - Standard Deviation of Red, Green, Blue channels
    """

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
        "Green_Std": np.std(green),

        "Blue_Mean": np.mean(blue),
        "Blue_Std": np.std(blue)
    }


# =====================================================
# 5. HOG Features
# =====================================================

def extract_hog_features(cell_image):
    """
    Extract Histogram of Oriented Gradients features.
    """

    if len(cell_image.shape) == 3:
        gray = cv2.cvtColor(cell_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = cell_image.copy()

    gray = cv2.resize(gray, (64, 64))

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )

    features = {}

    for i, value in enumerate(hog_features):
        features[f"HOG_{i}"] = value

    return features


def feature_columns():
    """Return the stable feature order used by the trained classifiers."""
    return [
        "Area", "Perimeter", "Circularity", "Aspect_Ratio", "Solidity", "Extent",
        "GLCM_Contrast", "GLCM_Dissimilarity", "GLCM_Homogeneity",
        "GLCM_Energy", "GLCM_Correlation",
        *(f"LBP_{index}" for index in range(LBP_POINTS + 2)),
        "Red_Mean", "Red_Std", "Green_Mean", "Green_Std", "Blue_Mean", "Blue_Std",
    ]
