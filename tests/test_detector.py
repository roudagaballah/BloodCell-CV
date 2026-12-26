"""Tests for the end-to-end traditional CV detector."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import src.detector as detector_module
from src.detector import BloodCellDetector, load_artifacts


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
