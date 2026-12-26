# """Tests for resize, denoise, CLAHE, and augmentation behavior."""


"""Tests for preprocessing and data helpers.
Run from the project root: pytest tests/
"""

import cv2
import numpy as np
import pytest

import config.params as cfg
from src import data, preprocess as pp


# Helper: create a black image with a white square and its box
def make_square():
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[40:90, 150:220] = 255

    boxes = np.array([[150, 40, 220, 90]], dtype=float)
    return img, boxes


# Helper: check that the box still covers the white square
def box_is_white(img, box, margin=1):
    x1, y1, x2, y2 = np.round(box[0]).astype(int)
    return img[y1+margin:y2-margin, x1+margin:x2-margin].min() == 255


# ==================================================
# 1. Resize and Bounding Boxes
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [(480, 640), (575, 575), (363, 360), (256, 256), (369, 366)]
)
def test_resize_output(shape):
    img = np.random.default_rng(0).integers(
        0, 255, (*shape, 3), dtype=np.uint8
    )

    out, _ = pp.resize_with_padding(img)

    assert out.shape == (
        cfg.PREPROCESS.target_size,
        cfg.PREPROCESS.target_size,
        3,
    )
    assert out.dtype == np.uint8


def test_resize_keeps_aspect_ratio():
    img = np.full((480, 640, 3), 255, dtype=np.uint8)

    out, (sx, sy, x_off, y_off) = pp.resize_with_padding(
        img, pad="black"
    )

    assert sx == pytest.approx(sy, abs=0.01)
    assert x_off == 0 and y_off > 0
    assert out[0].max() == 0 and out[-1].max() == 0


def test_background_padding():
    img = np.full((480, 640, 3), 200, dtype=np.uint8)

    out, _ = pp.resize_with_padding(img, pad="background")

    assert out[0].min() == 200


def test_boxes_follow_resize():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:200, 300:400] = 255

    out, tf = pp.resize_with_padding(img, pad="black")
    boxes = pp.transform_boxes([[300, 100, 400, 200]], tf)

    assert box_is_white(out, boxes, margin=2)


def test_boxes_stay_inside_canvas():
    boxes = np.array([
        [-10, -10, 700, 500],
        [600, 400, 640, 480]
    ], dtype=float)

    _, tf = pp.resize_with_padding(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    out = pp.transform_boxes(boxes, tf)

    assert out.min() >= 0
    assert out.max() <= cfg.PREPROCESS.target_size


def test_invalid_images():
    with pytest.raises(ValueError):
        pp.resize_with_padding(np.zeros((10, 10), dtype=np.uint8))

    with pytest.raises(ValueError):
        pp.apply_clahe(np.zeros((10, 10, 3), dtype=np.float32))


# ==================================================
# 2. Gaussian Blur and CLAHE
# ==================================================

def test_blur_and_clahe_output():
    img = np.random.default_rng(1).integers(
        0, 255, (256, 256, 3), dtype=np.uint8
    )

    for out in [pp.apply_gaussian_blur(img), pp.apply_clahe(img)]:
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_blur_reduces_noise():
    img = np.random.default_rng(2).integers(
        0, 255, (64, 64, 3), dtype=np.uint8
    )

    assert np.array_equal(
        pp.apply_gaussian_blur(img, (1, 1)), img
    )

    assert pp.apply_gaussian_blur(img, (5, 5)).std() < img.std()


def test_clahe_increases_contrast():
    rng = np.random.default_rng(3)

    img = (
        120 + rng.integers(0, 15, (128, 128, 3))
    ).astype(np.uint8)

    out = pp.apply_clahe(img)

    assert out.std() > img.std()


def test_clahe_preserves_color_channels():
    img = np.full((64, 64, 3), (150, 90, 200), dtype=np.uint8)
    out = pp.apply_clahe(img)

    lab_in = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)

    a_in, b_in = lab_in[..., 1:].reshape(-1, 2).mean(0)
    a_out, b_out = lab_out[..., 1:].reshape(-1, 2).mean(0)

    assert abs(a_in - a_out) < 3
    assert abs(b_in - b_out) < 3


# ==================================================
# 3. Gamma Correction and Color Normalization
# ==================================================

def test_gamma_correction_output_and_identity():
    img = np.random.default_rng(5).integers(
        0, 256, (64, 64, 3), dtype=np.uint8
    )

    out = pp.apply_gamma_correction(img, gamma=1.0)

    assert np.array_equal(out, img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_gamma_correction_changes_brightness():
    img = np.full((32, 32, 3), 128, dtype=np.uint8)

    bright = pp.apply_gamma_correction(img, gamma=0.5)
    dark = pp.apply_gamma_correction(img, gamma=2.0)

    assert bright.mean() > img.mean()
    assert dark.mean() < img.mean()


@pytest.mark.parametrize("gamma", [0, -1, "one"])
def test_gamma_correction_rejects_invalid_gamma(gamma):
    img = np.zeros((16, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        pp.apply_gamma_correction(img, gamma)


def test_color_normalization_output():
    rng = np.random.default_rng(6)
    img = rng.integers(40, 220, (64, 64, 3), dtype=np.uint8)

    out = pp.normalize_color(img)

    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, img)

    out_float = out.astype(np.float32)
    assert abs(out_float.mean() - 127.5) < 4


def test_uniform_color_normalization():
    img = np.full((16, 16, 3), 90, dtype=np.uint8)

    out = pp.normalize_color(img)

    assert np.array_equal(out, np.full((16, 16, 3), 128, dtype=np.uint8))


# ==================================================
# 3. Data Augmentation
# ==================================================

@pytest.mark.parametrize(
    "fn",
    [pp.flip_h, pp.flip_v, pp.rotate90_cw]
)
def test_geometric_augmentations(fn):
    img, boxes = make_square()

    out_img, out_boxes = fn(img, boxes)

    assert box_is_white(out_img, out_boxes)
    assert out_img.sum() == img.sum()


def test_four_rotations_restore_image():
    img, boxes = make_square()

    for _ in range(4):
        img, boxes = pp.rotate90_cw(img, boxes)

    original_img, original_boxes = make_square()

    assert np.array_equal(img, original_img)
    assert np.allclose(boxes, original_boxes)


def test_rotation_requires_square_image():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    boxes = np.zeros((0, 4))

    with pytest.raises(ValueError):
        pp.rotate90_cw(img, boxes)


def test_augmentation_is_reproducible():
    img, boxes = make_square()

    a_img, a_boxes = pp.augment(img, boxes, pp.make_rng(7))
    b_img, b_boxes = pp.augment(img, boxes, pp.make_rng(7))

    assert np.array_equal(a_img, b_img)
    assert np.allclose(a_boxes, b_boxes)


def test_augmentation_keeps_boxes_on_objects():
    img, boxes = make_square()
    rng = pp.make_rng(0)

    for _ in range(50):
        out_img, out_boxes = pp.augment(img, boxes, rng)

        x1, y1, x2, y2 = np.round(out_boxes[0]).astype(int)
        inner = out_img[y1+2:y2-2, x1+2:x2-2]

        assert inner.min() > 150


# ==================================================
# 4. Full Preprocessing Pipeline
# ==================================================

def test_preprocess_image():
    img = np.random.default_rng(4).integers(
        0, 255, (480, 640, 3), dtype=np.uint8
    )

    out, tf = pp.preprocess_image(img)

    assert out.shape == (
        cfg.PREPROCESS.target_size,
        cfg.PREPROCESS.target_size,
        3,
    )
    assert len(tf) == 4

    _, _, stages = pp.preprocess_image(img, return_stages=True)

    assert set(stages) == {"resized", "blurred"}


def test_preprocess_sample():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[100:200, 300:400] = 255

    boxes = [[300, 100, 400, 200]]

    # Validation should remain unchanged
    val1, boxes1 = pp.preprocess_sample(img, boxes, train=False)
    val2, boxes2 = pp.preprocess_sample(img, boxes, train=False)

    assert np.array_equal(val1, val2)
    assert np.allclose(boxes1, boxes2)

    # Training should apply random augmentation
    changed = False

    for seed in range(20):
        _, aug_boxes = pp.preprocess_sample(
            img, boxes, train=True, rng=pp.make_rng(seed)
        )

        if not np.allclose(aug_boxes, boxes1):
            changed = True
            break

    assert changed


# ==================================================
# 5. Data Helpers
# ==================================================

def test_yolo_to_xyxy_roundtrip(tmp_path):
    txt = tmp_path / "a.txt"

    txt.write_text(
        "1 0.5 0.5 0.2 0.4\n"
        "\n"
        "2 0.25 0.75 0.1 0.1\n"
    )

    labels = data.load_yolo_labels(txt)
    cls, boxes = data.yolo_to_xyxy(labels, 200, 100)

    assert cls.tolist() == [1, 2]
    assert np.allclose(boxes[0], [80, 30, 120, 70])


def test_missing_label_file():
    labels = data.load_yolo_labels("missing_label.txt")

    assert labels.shape == (0, 5)


def test_malformed_label_file(tmp_path):
    txt = tmp_path / "bad.txt"
    txt.write_text("1 0.5 0.5\n")

    with pytest.raises(ValueError):
        data.load_yolo_labels(txt)
