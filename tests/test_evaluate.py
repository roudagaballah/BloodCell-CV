"""Tests for scripts/evaluate.py using tiny synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

import scripts.evaluate as evaluate
from src.features_extraction import feature_columns
from src.preprocess import preprocess_image, transform_boxes

# 100x100 image with one WBC (class 0) and one RBC (class 1).
LABELS = "0 0.5 0.5 0.4 0.4\n1 0.25 0.25 0.2 0.2\n"
WBC_BOX = (30.0, 30.0, 70.0, 70.0)
RBC_BOX = (15.0, 15.0, 35.0, 35.0)


class _Echo:
    """Stub model: predicts the class stored in the first feature."""

    def predict(self, features):
        return np.rint(np.asarray(features)[:, 0]).astype(int)


def _write_dataset(root: Path, *, with_label: bool = True) -> Path:
    image_dir = root / "images" / "test"
    label_dir = root / "labels" / "test"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    cv2.circle(image, (50, 50), 20, (0, 0, 0), -1)
    image_path = image_dir / "cell.png"
    assert cv2.imwrite(str(image_path), image)
    if with_label:
        (label_dir / "cell.txt").write_text(LABELS, encoding="utf-8")
    return image_path


def _write_features_csv(path: Path, class_ids: list[int], predicted: list[int]) -> None:
    """Rows whose first feature (``Area``) is what the stub model predicts."""
    rows = []
    for class_id, prediction in zip(class_ids, predicted):
        row = {"image_id": "cell.png", "class_id": class_id}
        row.update({name: 0.0 for name in feature_columns()})
        row[feature_columns()[0]] = float(prediction)
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


# ==================================================
# Classification
# ==================================================

def test_evaluate_classification(tmp_path: Path) -> None:
    csv_path = tmp_path / "test_features.csv"
    _write_features_csv(csv_path, [0, 1, 1, 2, 3], [0, 1, 0, 2, 3])

    metrics = evaluate.evaluate_classification(
        _Echo(), "test", features_csv=csv_path
    )

    assert metrics["num_samples"] == 5
    assert metrics["accuracy"] == pytest.approx(0.8)
    assert metrics["per_class"]["RBC"]["recall"] == pytest.approx(0.5)


def test_evaluate_classification_validates_csv(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build_features"):
        evaluate.evaluate_classification(
            _Echo(), "test", features_csv=tmp_path / "nope.csv"
        )

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"class_id": [0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        evaluate.evaluate_classification(_Echo(), "test", features_csv=bad_csv)

    with pytest.raises(ValueError, match="Unknown split"):
        evaluate.evaluate_classification(_Echo(), "holdout")


def test_load_artifacts_round_trip_and_missing(tmp_path: Path) -> None:
    from sklearn.dummy import DummyClassifier

    features = np.arange(20, dtype=float).reshape(10, 2)
    model = DummyClassifier(strategy="most_frequent").fit(features, [0] * 10)
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        evaluate.load_artifacts(tmp_path / "missing.joblib")

    loaded_model = evaluate.load_artifacts(model_path)
    assert loaded_model.predict(features).tolist() == [0] * 10


# ==================================================
# Detection
# ==================================================

def _perfect_detector(boxes_by_class):
    def detect(image):
        return [
            {"class_id": class_id, "confidence": 0.9, "box": box}
            for class_id, box in boxes_by_class
        ]

    return detect


def test_evaluate_detection_perfect_detector(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    detect = _perfect_detector([(0, WBC_BOX), (1, RBC_BOX)])

    metrics = evaluate.evaluate_detection(detect, "test", data_root=tmp_path)

    assert metrics["num_images"] == 1
    assert metrics["mAP"] == pytest.approx(1.0)
    assert metrics["mean_iou"] == pytest.approx(1.0)
    assert metrics["per_class"]["Platelet"]["AP"] is None


def test_evaluate_detection_counts_missed_and_spurious_boxes(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    # RBC missed entirely; one extra WBC detection that matches nothing.
    detect = _perfect_detector([(0, WBC_BOX), (0, (0.0, 80.0, 10.0, 95.0))])

    metrics = evaluate.evaluate_detection(detect, "test", data_root=tmp_path)

    assert metrics["per_class"]["RBC"]["fn"] == 1
    assert metrics["per_class"]["RBC"]["AP"] == 0.0
    assert metrics["per_class"]["WBC"]["fp"] == 1
    assert metrics["mAP"] == pytest.approx((1.0 + 0.0) / 2)


def test_evaluate_detection_processed_box_space(tmp_path: Path) -> None:
    image_path = _write_dataset(tmp_path)
    image = cv2.imread(str(image_path))
    _, transform = preprocess_image(image)
    processed_boxes = transform_boxes(np.array([WBC_BOX, RBC_BOX]), transform, target=256)
    detect = _perfect_detector([(0, processed_boxes[0].tolist()), (1, processed_boxes[1].tolist())])

    in_processed = evaluate.evaluate_detection(
        detect, "test", data_root=tmp_path, box_space="processed"
    )
    in_original = evaluate.evaluate_detection(
        detect, "test", data_root=tmp_path, box_space="original"
    )

    assert in_processed["mAP"] == pytest.approx(1.0)
    assert in_original["mAP"] < 1.0  # wrong space must not score as perfect


def test_evaluate_detection_validates_input(tmp_path: Path) -> None:
    _write_dataset(tmp_path, with_label=False)
    with pytest.raises(FileNotFoundError, match="Label file not found"):
        evaluate.evaluate_detection(lambda image: [], "test", data_root=tmp_path)
    with pytest.raises(ValueError, match="box_space"):
        evaluate.evaluate_detection(lambda image: [], "test", data_root=tmp_path, box_space="x")
    with pytest.raises(ValueError, match="Unknown split"):
        evaluate.evaluate_detection(lambda image: [], "holdout", data_root=tmp_path)


# ==================================================
# Output and CLI
# ==================================================

def test_write_metrics_rejects_nan(tmp_path: Path) -> None:
    path = evaluate.write_metrics({"mAP": 0.5}, tmp_path / "out" / "metrics.json")
    assert json.loads(path.read_text(encoding="utf-8")) == {"mAP": 0.5}

    with pytest.raises(ValueError):
        evaluate.write_metrics({"mAP": float("nan")}, tmp_path / "bad.json")


def test_main_with_detection_uses_detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "test_features.csv"
    _write_features_csv(csv_path, [0, 1, 2, 3], [0, 1, 2, 3])
    joblib.dump(_Echo(), tmp_path / "model.joblib")
    _write_dataset(tmp_path)

    monkeypatch.setattr(evaluate, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(evaluate, "FEATURE_CSV_BY_SPLIT", {"test": csv_path})
    monkeypatch.setattr(evaluate, "METRICS_JSON", tmp_path / "metrics.json")
    monkeypatch.setattr(evaluate, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        evaluate,
        "_load_detect_fn",
        lambda: _perfect_detector([(0, WBC_BOX), (1, RBC_BOX)]),
    )

    metrics = evaluate.main(["--detection"])

    assert metrics["detection"]["mAP"] == pytest.approx(1.0)
    assert metrics["detection"]["num_images"] == 1


def test_main_writes_metrics_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    csv_path = tmp_path / "test_features.csv"
    _write_features_csv(csv_path, [0, 1, 2, 3], [0, 1, 2, 3])
    joblib.dump(_Echo(), tmp_path / "model.joblib")

    monkeypatch.setattr(evaluate, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(evaluate, "FEATURE_CSV_BY_SPLIT", {"test": csv_path})
    monkeypatch.setattr(evaluate, "METRICS_JSON", tmp_path / "metrics.json")

    metrics = evaluate.main([])

    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["split"] == "test"
    assert saved["detection"] is None
    assert saved["classification"]["accuracy"] == pytest.approx(1.0)
    assert metrics["classification"]["num_samples"] == 4
    assert "Accuracy: 1.0000" in capsys.readouterr().out
