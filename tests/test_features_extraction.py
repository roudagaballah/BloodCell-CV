"""Tests for geometric, texture, color, and HOG feature extraction."""

from __future__ import annotations

from src.features_extraction import (
    extract_color_features,
    extract_geometrical_features,
    extract_glcm_features,
    extract_largest_contour,
    extract_lbp_features,
)
import cv2
import numpy as np
import pytest


def test_extract_geometric_features() -> None:
    mask = np.zeros((20, 20), dtype=np.uint8)
    cv2.rectangle(mask, (4, 4), (15, 15), 255, -1)
    contour = extract_largest_contour(mask)

    features = extract_geometrical_features(contour)

    assert features["Area"] == 121.0
    assert features["Perimeter"] == 44.0
    assert features["Aspect_Ratio"] == 1.0
    assert features["Solidity"] == 1.0
    assert features["Extent"] == pytest.approx(121.0 / 144.0)


def test_extract_geometric_features_handles_invalid_contour() -> None:
    assert extract_geometrical_features(None) == {
        "Area": 0.0,
        "Perimeter": 0.0,
        "Circularity": 0.0,
        "Aspect_Ratio": 0.0,
        "Solidity": 0.0,
        "Extent": 0.0,
    }


def test_extract_largest_contour() -> None:
    mask = np.zeros((30, 30), dtype=np.uint8)
    cv2.circle(mask, (8, 8), 3, 255, -1)
    cv2.circle(mask, (22, 22), 8, 255, -1)

    contour = extract_largest_contour(mask)

    assert contour is not None
    assert cv2.contourArea(contour) > 100
    assert extract_largest_contour(np.zeros((30, 30), dtype=np.uint8)) is None


def test_extract_texture_features() -> None:
    pass


def test_extract_color_features() -> None:
    pass


def test_extract_hog_features() -> None:
    pass
