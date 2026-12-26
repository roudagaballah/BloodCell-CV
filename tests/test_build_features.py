"""Tests for the simple per-split feature builder."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

import scripts.build_features as build_features
from scripts.build_features import BuildFeatures
from src.features_extraction import feature_columns


def _write_test_dataset(
    root: Path, *, with_label: bool = True
) -> Path:
    image_dir = root / "images" / "train"
    label_dir = root / "labels" / "train"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    image = np.full((64, 64, 3), 255, dtype=np.uint8)
    cv2.circle(image, (32, 32), 16, (0, 0, 0), -1)
    image_path = image_dir / "cell.png"
    assert cv2.imwrite(str(image_path), image)

    if with_label:
        (label_dir / "cell.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n",
            encoding="utf-8",
        )
    return image_path


def test_builder_processes_image_and_saves_dataframe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = _write_test_dataset(tmp_path)
    output_dir = tmp_path / "processed"
    monkeypatch.setattr(build_features, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(build_features, "PROCESSED_DATA_DIR", output_dir)

    builder = BuildFeatures("train")
    builder.process_image(image_path)
    dataframe = builder.dataframe
    output_path = builder.save_csv()

    assert list(dataframe.columns) == [
        *builder.METADATA_COLUMNS,
        *feature_columns(),
    ]
    assert output_path == output_dir / "train_features.csv"
    with output_path.open(newline="", encoding="utf-8") as csv_file:
        assert next(csv.reader(csv_file)) == list(dataframe.columns)


def test_builder_requires_a_label_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_path = _write_test_dataset(tmp_path, with_label=False)
    monkeypatch.setattr(build_features, "RAW_DATA_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="Label file not found"):
        BuildFeatures("train").process_image(image_path)


def test_builder_accepts_injected_paths_and_config(
    tmp_path: Path,
) -> None:
    image_path = _write_test_dataset(tmp_path)
    data_root = tmp_path
    processed_dir = tmp_path / "custom_processed"
    config = build_features.cfg.DatasetBuildParams(
        match_iou=0.6,
        ignore_iou=0.2,
    )

    builder = BuildFeatures(
        "train",
        data_root=data_root,
        processed_dir=processed_dir,
        config=config,
    )

    assert builder.data_root == data_root
    assert builder.output_path == processed_dir / "train_features.csv"
    assert builder.config.match_iou == 0.6
    builder.process_image(image_path)
