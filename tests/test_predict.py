"""Tests for scripts/predict.py and single-image inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import scripts.predict as predict_module
import src.detector as detector_module
from src.detector import BloodCellDetector


class _StubModel:
    classes_ = np.array([0, 1, 2, 3])

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, features):
        return np.tile(self.probabilities, (len(features), 1))


class _FakeDetector:
    detections: list[dict] = []

    def __init__(self, model_path=None, confidence_threshold=0.0):
        self.confidence_threshold = confidence_threshold

    def detect(self, image):
        return [
            detection
            for detection in self.detections
            if detection["confidence"] >= self.confidence_threshold
        ]


def _write_image(path: Path, *, blank: bool = False) -> Path:
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    if not blank:
        cv2.circle(image, (50, 50), 20, (0, 0, 0), -1)
    assert cv2.imwrite(str(path), image)
    return path


def test_predict_returns_detections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_image(tmp_path / "cell.png")
    detection = {
        "class_id": 0,
        "class_name": "WBC",
        "confidence": 0.9,
        "box": [10.0, 10.0, 40.0, 40.0],
    }
    _FakeDetector.detections = [detection]
    monkeypatch.setattr(predict_module, "BloodCellDetector", _FakeDetector)

    assert predict_module.predict(image_path) == [detection]


def test_predict_filters_background_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_image(tmp_path / "cell.png")
    monkeypatch.setattr(
        detector_module,
        "load_artifacts",
        lambda path=None: _StubModel([0.1, 0.1, 0.1, 0.7]),
    )

    assert predict_module.predict(image_path) == []


def test_predict_blank_image_returns_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_image(tmp_path / "blank.png", blank=True)
    monkeypatch.setattr(
        detector_module,
        "load_artifacts",
        lambda path=None: _StubModel([0.9, 0.03, 0.03, 0.04]),
    )

    assert predict_module.predict(image_path) == []


def test_predict_missing_image(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Image not found"):
        predict_module.predict(tmp_path / "missing.png")


def test_predict_unreadable_image(tmp_path: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_text("not an image", encoding="utf-8")

    with pytest.raises(ValueError, match="Could not read image"):
        predict_module.predict(path)


def test_predict_missing_model_artifact(tmp_path: Path) -> None:
    image_path = _write_image(tmp_path / "cell.png")

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        predict_module.predict(
            image_path,
            model_path=tmp_path / "missing.joblib",
        )


def test_main_prints_counts_and_filters_confidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = _write_image(tmp_path / "cell.png")
    _FakeDetector.detections = [
        {
            "class_id": 0,
            "class_name": "WBC",
            "confidence": 0.9,
            "box": [10.0, 10.0, 40.0, 40.0],
        },
        {
            "class_id": 1,
            "class_name": "RBC",
            "confidence": 0.4,
            "box": [50.0, 50.0, 80.0, 80.0],
        },
    ]
    monkeypatch.setattr(predict_module, "BloodCellDetector", _FakeDetector)

    detections = predict_module.main(
        [str(image_path), "--confidence", "0.8"]
    )

    assert [detection["class_name"] for detection in detections] == ["WBC"]
    output = capsys.readouterr().out
    assert "Detected cells: 1" in output
    assert "WBC: 1" in output
    assert "RBC: 0" in output


def test_main_writes_annotated_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = _write_image(tmp_path / "cell.png")
    output_path = tmp_path / "out" / "annotated.png"
    _FakeDetector.detections = [
        {
            "class_id": 0,
            "class_name": "WBC",
            "confidence": 0.9,
            "box": [10.0, 10.0, 40.0, 40.0],
        }
    ]
    monkeypatch.setattr(predict_module, "BloodCellDetector", _FakeDetector)

    detections = predict_module.main(
        [str(image_path), "--output", str(output_path)]
    )

    assert len(detections) == 1
    assert output_path.is_file()
    assert cv2.imread(str(output_path)).shape == (100, 100, 3)


def test_main_reports_missing_image(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        predict_module.main([str(tmp_path / "missing.png")])

    assert "Image not found" in capsys.readouterr().err


def test_main_reports_missing_model(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    image_path = _write_image(tmp_path / "cell.png")

    with pytest.raises(SystemExit):
        predict_module.main([
            str(image_path),
            "--model-path",
            str(tmp_path / "missing.joblib"),
        ])

    assert "Model artifact not found" in capsys.readouterr().err
