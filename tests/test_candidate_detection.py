
import cv2
import numpy as np
import pytest

from src.candidate_detection import (
    detect_candidates,
    apply_nms,
    components_with_stats,
    segment_hsv,
    segment_lab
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


def test_nms_removes_overlapping_candidates():
    candidates = [
        (10, 10, 40, 40, 1600),
        (12, 12, 38, 38, 1444),
        (100, 100, 30, 30, 900)
    ]

    result = apply_nms(candidates, iou_threshold=0.3)

    assert len(result) == 2
    assert candidates[0] in result
    assert candidates[2] in result


def test_nms_keeps_non_overlapping_candidates():
    candidates = [
        (10, 10, 20, 20, 400),
        (100, 100, 20, 20, 400)
    ]

    result = apply_nms(candidates, iou_threshold=0.3)

    assert len(result) == 2


def test_nms_empty_candidates():
    assert apply_nms([]) == []


def test_nms_keeps_highest_score():
    candidates = [
        (10, 10, 40, 40, 1600),
        (12, 12, 38, 38, 900)
    ]

    result = apply_nms(candidates, iou_threshold=0.3)

    assert result == [candidates[0]]


def test_segment_hsv_returns_binary_mask():
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    cv2.circle(image, (32, 32), 12, (20, 20, 220), -1)

    combined_mask, pink_mask, purple_mask = segment_hsv(image)

    assert combined_mask.shape == (64, 64)
    assert combined_mask.dtype == np.uint8
    assert cv2.countNonZero(combined_mask) > 0
    assert pink_mask.shape == (64, 64)
    assert purple_mask.shape == (64, 64)


def test_segment_lab_returns_binary_mask():
    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    cv2.circle(image, (32, 32), 12, (200, 40, 120), -1)

    result = segment_lab(image)

    assert result.shape == (64, 64)
    assert result.dtype == np.uint8
    assert cv2.countNonZero(result) > 0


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
