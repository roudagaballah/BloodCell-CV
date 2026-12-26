"""Tests for the end-to-end traditional CV detector."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import config.paths as paths
import src.detector as detector_module
from src.detector import BloodCellDetector, DetectionDetails, load_artifacts


class _StubModel:
    classes_ = np.array([0, 1, 2, 3])

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, features):
        return np.tile(self.probabilities, (len(features), 1))


def _image() -> np.ndarray:
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.circle(image, (50, 50), 20, (0, 0, 0), -1)
    return image


def test_load_artifacts_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_artifacts(tmp_path / "missing.joblib")


def test_detect_returns_class_and_box(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _StubModel([0.9, 0.03, 0.03, 0.04])
    monkeypatch.setattr(detector_module, "load_artifacts", lambda path=None: model)
    detector = BloodCellDetector(confidence_threshold=0.5)

    detections = detector.detect(_image())

    assert detections
    for detection in detections:
        assert detection["class_id"] == 0
        assert detection["class_name"] == "WBC"
        assert detection["confidence"] == pytest.approx(0.9)
        x1, y1, x2, y2 = detection["box"]
        assert 0 <= x1 < x2 <= 100
        assert 0 <= y1 < y2 <= 100


def test_detect_filters_background_and_low_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        detector_module,
        "load_artifacts",
        lambda path=None: _StubModel([0.1, 0.1, 0.1, 0.7]),
    )
    detector = BloodCellDetector()
    assert detector.detect(_image()) == []

    monkeypatch.setattr(
        detector_module,
        "load_artifacts",
        lambda path=None: _StubModel([0.2, 0.6, 0.1, 0.1]),
    )
    detector = BloodCellDetector(confidence_threshold=0.9)
    assert detector.detect(_image()) == []


def test_detector_accepts_injected_model(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("load_artifacts should not be called")

    monkeypatch.setattr(detector_module, "load_artifacts", fail)
    detector = BloodCellDetector(model=_StubModel([0.9, 0.03, 0.03, 0.04]))

    assert detector.detect(_image())


def test_detector_rejects_model_and_model_path() -> None:
    with pytest.raises(ValueError, match="either model or model_path"):
        BloodCellDetector(
            model_path="model.joblib",
            model=_StubModel([0.9, 0.03, 0.03, 0.04]),
        )


def test_detect_with_details_exposes_pipeline_fields() -> None:
    detector = BloodCellDetector(model=_StubModel([0.9, 0.03, 0.03, 0.04]))

    details = detector.detect_with_details(_image())

    assert isinstance(details, DetectionDetails)
    assert details.processed.shape == (256, 256, 3)
    assert details.mask.shape == (256, 256)
    assert details.detections
    assert len(details.candidate_boxes) == (
        len(details.detections) + details.background_count + details.duplicate_count
    )
    assert details.background_count == 0
    assert details.duplicate_count == 0
    for x1, y1, x2, y2 in details.candidate_boxes:
        assert 0 <= x1 < x2 <= 100
        assert 0 <= y1 < y2 <= 100


def test_detect_with_details_counts_background() -> None:
    detector = BloodCellDetector(model=_StubModel([0.1, 0.1, 0.1, 0.7]))

    details = detector.detect_with_details(_image())

    assert details.detections == []
    assert details.candidate_boxes
    assert details.background_count == len(details.candidate_boxes)
    assert details.duplicate_count == 0


def test_detect_with_details_counts_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = {name: 1.0 for name in detector_module.feature_columns()}
    monkeypatch.setattr(
        detector_module,
        "preprocess_image",
        lambda image: (
            np.zeros((256, 256, 3), dtype=np.uint8),
            (1.0, 1.0, 0.0, 0.0),
        ),
    )
    monkeypatch.setattr(
        detector_module,
        "detect_candidates",
        lambda processed: {
            "candidates": [
                (10, 10, 20, 20, 400),
                (11, 11, 20, 20, 400),
            ],
            "inverted_binary": np.zeros((256, 256), dtype=np.uint8),
        },
    )
    monkeypatch.setattr(
        detector_module,
        "extract_candidate_features",
        lambda *args, **kwargs: features,
    )
    detector = BloodCellDetector(model=_StubModel([0.9, 0.03, 0.03, 0.04]))

    details = detector.detect_with_details(
        np.zeros((100, 100, 3), dtype=np.uint8)
    )

    assert len(details.candidate_boxes) == 2
    assert len(details.detections) == 1
    assert details.background_count == 0
    assert details.duplicate_count == 1


def test_candidate_boxes_match_build_features() -> None:
    image_dir = paths.RAW_DATA_DIR / "images" / "test"
    if not image_dir.is_dir():
        pytest.skip("dataset not available")

    from scripts.build_features import BuildFeatures
    from src import preprocess as pp
    from src.data import read_image

    detector = BloodCellDetector(model=_StubModel([0.9, 0.03, 0.03, 0.04]))
    for path in sorted(image_dir.glob("*.png"))[:5]:
        builder = BuildFeatures("test")
        builder.process_image(path)
        if builder.dataframe.empty:
            continue

        image = read_image(path)
        _, transform = pp.preprocess_image(image)
        expected_boxes = pp.inverse_transform_boxes(
            [
                [
                    row.candidate_x,
                    row.candidate_y,
                    row.candidate_x + row.candidate_width,
                    row.candidate_y + row.candidate_height,
                ]
                for row in builder.dataframe.itertuples()
            ],
            transform,
            image.shape[1],
            image.shape[0],
        )
        details = detector.detect_with_details(image)
        actual_boxes = np.asarray(details.candidate_boxes, dtype=float).reshape(-1, 4)

        for expected_box in expected_boxes:
            assert np.any(
                np.all(
                    np.isclose(actual_boxes, expected_box, rtol=1e-9, atol=1e-6),
                    axis=1,
                )
            )
