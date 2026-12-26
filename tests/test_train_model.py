"""Tests for the single-model training script."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import scripts.train_model as train_model
from src.features_extraction import feature_columns


def _feature_frame(class_ids: list[int]) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "image_id": [f"{index}.png" for index in range(len(class_ids))],
        "candidate_x": np.arange(len(class_ids)),
        "candidate_y": np.arange(len(class_ids)),
        "candidate_width": np.full(len(class_ids), 10),
        "candidate_height": np.full(len(class_ids), 10),
        "matched_iou": np.ones(len(class_ids)),
        "class_id": class_ids,
        "class_name": ["WBC" if value == 0 else "RBC" for value in class_ids],
    }
    for column in feature_columns():
        data[column] = rng.normal(size=len(class_ids))
    return pd.DataFrame(data)


def test_unknown_model_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        train_model.TrainModel("support_vector_machine")


def test_model_factories_use_config_parameters() -> None:
    xgb = train_model.TrainModel("xgboost").model
    rf = train_model.TrainModel("random_forest").model

    assert xgb.n_estimators == 200
    assert xgb.learning_rate == 0.1
    assert xgb.max_depth == 6
    assert rf.n_estimators == 200
    assert rf.n_jobs == -1


def test_load_train_data_uses_feature_columns_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_csv = tmp_path / "train_features.csv"
    frame = _feature_frame([0, 1, 2, 3])
    frame = frame[list(reversed(frame.columns))]
    frame.to_csv(train_csv, index=False)
    monkeypatch.setattr(
        train_model.paths,
        "FEATURE_CSV_BY_SPLIT",
        {"train": train_csv},
    )

    features, target = train_model.TrainModel("xgboost").load_train_data()

    assert list(features.columns) == feature_columns()
    assert target.tolist() == [0, 1, 2, 3]


def test_fit_applies_balanced_sample_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    class _Recorder:
        def fit(self, features, target, sample_weight=None):
            captured["sample_weight"] = sample_weight

    trainer = train_model.TrainModel("xgboost")
    trainer.model = _Recorder()
    monkeypatch.setattr(
        trainer,
        "load_train_data",
        lambda: (
            pd.DataFrame({"Area": [0.0, 1.0, 2.0]}),
            pd.Series([0, 0, 1]),
        ),
    )

    trainer.fit()

    weights = captured["sample_weight"]
    assert len(weights) == 3
    assert np.isclose(weights[0], weights[1])
    assert not np.isclose(weights[0], weights[2])


def test_save_writes_model_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "model.joblib"
    monkeypatch.setattr(train_model.paths, "MODEL_PATH", model_path)
    trainer = train_model.TrainModel("xgboost")
    trainer.model = {"marker": "trained"}

    saved_path = trainer.save()

    assert saved_path == model_path
    assert joblib.load(model_path) == {"marker": "trained"}
