import cv2
import numpy as np
import pytest

from src.candidate_detection import (
    components_with_stats,
    detect_candidates,
    fill_holes,
)


def test_invalid_input_type():
    with pytest.raises(TypeError):
        detect_candidates("image")


def test_invalid_input_dtype():
    image = np.zeros((256, 256, 3), dtype=np.float32)

    with pytest.raises(ValueError):
        detect_candidates(image)


def test_invalid_input_shape():
    image = np.zeros((256, 256), dtype=np.uint8)

    with pytest.raises(ValueError):
        detect_candidates(image)


def test_output_structure():
    image = np.full((256, 256, 3), 255, dtype=np.uint8)

    result = detect_candidates(image)

    assert isinstance(result, dict)
    assert "binary" in result
    assert "inverted_binary" in result
    assert "candidates" in result


def test_binary_shape_and_dtype():
    image = np.full((256, 256, 3), 255, dtype=np.uint8)

    result = detect_candidates(image)

    assert result["binary"].shape == (256, 256)
    assert result["binary"].dtype == np.uint8

    assert result["inverted_binary"].shape == (256, 256)
    assert result["inverted_binary"].dtype == np.uint8


def test_candidates_format():
    image = np.zeros((256, 256, 3), dtype=np.uint8)

    result = detect_candidates(image)

    assert isinstance(result["candidates"], list)

    for candidate in result["candidates"]:
        assert len(candidate) == 5
        assert all(isinstance(value, (int, np.integer)) for value in candidate)


def test_candidates_within_image_bounds():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(image, (128, 128), 30, (255, 255, 255), -1)

    result = detect_candidates(image)

    for x, y, w, h, area in result["candidates"]:
        assert x >= 0
        assert y >= 0
        assert x + w <= 256
        assert y + h <= 256


def test_candidates_detect_foreground_not_background():
    image = np.full((256, 256, 3), 255, dtype=np.uint8)
    cv2.circle(image, (128, 128), 25, (40, 40, 40), -1)

    result = detect_candidates(image)

    assert len(result["candidates"]) == 1
    x, y, width, height, area = result["candidates"][0]
    assert 100 <= x <= 128
    assert 100 <= y <= 128
    assert width < 100
    assert height < 100
    assert area < 5000


def test_reproducibility():
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(image, (128, 128), 30, (255, 255, 255), -1)

    result1 = detect_candidates(image)
    result2 = detect_candidates(image)

    assert result1["candidates"] == result2["candidates"]


def test_blank_image():
    image = np.full((256, 256, 3), 255, dtype=np.uint8)

    result = detect_candidates(image)

    assert result["candidates"] == []


def test_components_with_stats_extracts_candidates():
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(mask, (32, 32), 10, 255, -1)

    candidates, labels, stats, centroids = components_with_stats(mask)

    assert len(candidates) == 1
    assert labels.shape == (64, 64)
    assert stats.shape[1] == 5
    assert centroids.shape[1] == 2


def test_components_with_stats_filters_small_components():
    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(mask, (2, 2), (3, 3), 255, -1)
    cv2.circle(mask, (32, 32), 5, 255, -1)

    candidates, _, _, _ = components_with_stats(mask, min_area=10)

    assert len(candidates) == 1
    assert candidates[0][4] >= 10


def test_fill_holes_fills_interior():
    mask = np.zeros((32, 32), dtype=np.uint8)
    cv2.rectangle(mask, (8, 8), (24, 24), 255, -1)
    cv2.circle(mask, (16, 16), 4, 0, -1)

    filled = fill_holes(mask)

    assert filled[16, 16] == 255
