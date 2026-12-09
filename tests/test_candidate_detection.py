
"""Tests for candidate detection pipeline."""

import cv2
import numpy as np
import pytest

from src.candidate_detection import detect_candidates


def make_test_image():
    img = np.full((256, 256, 3), 255, dtype=np.uint8)

    cv2.circle(img, (80, 80), 20, (0, 0, 0), -1)
    cv2.circle(img, (170, 170), 15, (0, 0, 0), -1)

    return img


# ==================================================
# 1. Input Validation
# ==================================================

def test_invalid_input_type():
    with pytest.raises(TypeError):
        detect_candidates("image")


def test_invalid_dtype():
    img = np.zeros((256, 256, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        detect_candidates(img)


def test_invalid_image_shape():
    img = np.zeros((256, 256), dtype=np.uint8)

    with pytest.raises(ValueError):
        detect_candidates(img)


# ==================================================
# 2. Output Structure
# ==================================================

def test_output_structure():
    result = detect_candidates(make_test_image())

    assert isinstance(result, dict)
    assert "binary" in result
    assert "inverted_binary" in result
    assert "candidates" in result


def test_binary_output():
    result = detect_candidates(make_test_image())

    assert result["binary"].shape == (256, 256)
    assert result["inverted_binary"].shape == (256, 256)

    assert result["binary"].dtype == np.uint8
    assert result["inverted_binary"].dtype == np.uint8


# ==================================================
# 3. Candidate Extraction
# ==================================================

def test_candidates_are_list():
    result = detect_candidates(make_test_image())

    assert isinstance(result["candidates"], list)


def test_candidate_format():
    result = detect_candidates(make_test_image())

    for candidate in result["candidates"]:
        assert len(candidate) == 5

        x, y, w, h, area = candidate

        assert all(isinstance(v, int) for v in candidate)
        assert x >= 0 and y >= 0
        assert w > 0 and h > 0
        assert area >= 30


def test_candidates_inside_image():
    result = detect_candidates(make_test_image())

    for x, y, w, h, area in result["candidates"]:
        assert x + w <= 256
        assert y + h <= 256


def test_detection_is_reproducible():
    img = make_test_image()

    result1 = detect_candidates(img)
    result2 = detect_candidates(img)

    assert result1["candidates"] == result2["candidates"]
    assert np.array_equal(result1["binary"], result2["binary"])


def test_blank_image():
    img = np.full((256, 256, 3), 255, dtype=np.uint8)

    result = detect_candidates(img)

    assert result["candidates"] == []
