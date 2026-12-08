
"""Tests for dataset loading and label parsing."""

import cv2
import numpy as np
import pytest

from src.data import (
    list_images,
    label_path_for,
    read_image,
    load_yolo_labels,
    yolo_to_xyxy,
    find_image_with_class,
)


# ==================================================
# 1. List images
# ==================================================

def test_list_images(tmp_path):
    folder = tmp_path / "images" / "train"
    folder.mkdir(parents=True)

    (folder / "image1.jpg").touch()
    (folder / "image2.png").touch()
    (folder / "notes.txt").touch()

    images = list_images("train", tmp_path)

    assert len(images) == 2
    assert images[0].name == "image1.jpg"
    assert images[1].name == "image2.png"


def test_invalid_split(tmp_path):
    with pytest.raises(ValueError):
        list_images("invalid", tmp_path)


def test_missing_split_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_images("train", tmp_path)


# ==================================================
# 2. Label file path
# ==================================================

def test_label_path_for(tmp_path):
    img_path = tmp_path / "images" / "train" / "cell1.jpg"

    result = label_path_for(img_path, tmp_path)

    expected = tmp_path / "labels" / "train" / "cell1.txt"

    assert result == expected


# ==================================================
# 3. Read images
# ==================================================

def test_read_image(tmp_path):
    img = np.zeros((100, 100, 3), dtype=np.uint8)

    path = tmp_path / "test.jpg"
    assert cv2.imwrite(str(path), img)

    loaded = read_image(path)

    assert loaded.shape == (100, 100, 3)
    assert loaded.dtype == np.uint8


def test_read_invalid_image(tmp_path):
    path = tmp_path / "missing.jpg"

    with pytest.raises(ValueError):
        read_image(path)


# ==================================================
# 4. Load YOLO labels
# ==================================================

def test_load_yolo_labels(tmp_path):
    path = tmp_path / "labels.txt"

    path.write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "1 0.3 0.4 0.1 0.2\n"
    )

    labels = load_yolo_labels(path)

    assert labels.shape == (2, 5)
    assert labels.dtype == float

    np.testing.assert_allclose(
        labels[0],
        [0, 0.5, 0.5, 0.2, 0.4]
    )


def test_missing_label_file(tmp_path):
    path = tmp_path / "missing.txt"

    labels = load_yolo_labels(path)

    assert labels.shape == (0, 5)


def test_empty_label_file(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("")

    labels = load_yolo_labels(path)

    assert labels.shape == (0, 5)


def test_malformed_label_file(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("0 0.5 0.5 0.2\n")

    with pytest.raises(ValueError):
        load_yolo_labels(path)


# ==================================================
# 5. Convert YOLO to pixel coordinates
# ==================================================

def test_yolo_to_xyxy():
    labels = np.array([
        [1, 0.5, 0.5, 0.2, 0.4]
    ])

    classes, boxes = yolo_to_xyxy(
        labels,
        width=200,
        height=100
    )

    np.testing.assert_array_equal(classes, [1])

    np.testing.assert_allclose(
        boxes,
        [[80, 30, 120, 70]]
    )


def test_yolo_to_xyxy_empty():
    labels = np.zeros((0, 5))

    classes, boxes = yolo_to_xyxy(
        labels,
        width=200,
        height=100
    )

    assert classes.shape == (0,)
    assert boxes.shape == (0, 4)


# ==================================================
# 6. Find image containing a class
# ==================================================

def test_find_image_with_class(tmp_path):
    image_folder = tmp_path / "images" / "train"
    label_folder = tmp_path / "labels" / "train"

    image_folder.mkdir(parents=True)
    label_folder.mkdir(parents=True)

    img = np.zeros((50, 50, 3), dtype=np.uint8)

    image_path = image_folder / "cell1.jpg"
    cv2.imwrite(str(image_path), img)

    label_path = label_folder / "cell1.txt"
    label_path.write_text("2 0.5 0.5 0.2 0.2\n")

    result = find_image_with_class(
        "train",
        class_id=2,
        data_root=tmp_path
    )

    assert result == image_path


def test_find_image_without_class(tmp_path):
    image_folder = tmp_path / "images" / "train"
    label_folder = tmp_path / "labels" / "train"

    image_folder.mkdir(parents=True)
    label_folder.mkdir(parents=True)

    img = np.zeros((50, 50, 3), dtype=np.uint8)

    image_path = image_folder / "cell1.jpg"
    cv2.imwrite(str(image_path), img)

    label_path = label_folder / "cell1.txt"
    label_path.write_text("0 0.5 0.5 0.2 0.2\n")

    result = find_image_with_class(
        "train",
        class_id=2,
        data_root=tmp_path
    )

    assert result is None
