"""Tests for preprocessing and box transforms."""

import cv2
import numpy as np
import pytest

import config.params as cfg
from src import preprocess as pp


def box_is_white(img, box, margin=1):
    x1, y1, x2, y2 = np.round(box[0]).astype(int)
    return img[y1 + margin:y2 - margin, x1 + margin:x2 - margin].min() == 255


@pytest.mark.parametrize(
    "shape",
    [(480, 640), (575, 575), (363, 360), (256, 256), (369, 366)],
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
        [600, 400, 640, 480],
    ], dtype=float)

    _, tf = pp.resize_with_padding(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    out = pp.transform_boxes(boxes, tf)

    assert out.min() >= 0
    assert out.max() <= cfg.PREPROCESS.target_size


def test_inverse_transform_boxes_round_trip():
    _, tf = pp.resize_with_padding(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )
    boxes = np.array([[40, 60, 300, 200]], dtype=float)

    forward = pp.transform_boxes(boxes, tf)
    restored = pp.inverse_transform_boxes(forward, tf, 640, 480)

    np.testing.assert_allclose(restored, boxes, atol=1e-6)


def test_inverse_transform_boxes_clips_to_image():
    _, tf = pp.resize_with_padding(
        np.zeros((480, 640, 3), dtype=np.uint8)
    )

    restored = pp.inverse_transform_boxes(
        [[-100, -100, 1000, 1000]], tf, 640, 480
    )

    np.testing.assert_allclose(restored, [[0, 0, 640, 480]])


def test_invalid_images():
    with pytest.raises(ValueError):
        pp.resize_with_padding(np.zeros((10, 10), dtype=np.uint8))

    with pytest.raises(ValueError):
        pp.apply_gaussian_blur(np.zeros((10, 10), dtype=np.uint8))


def test_blur_and_preprocess_output():
    img = np.random.default_rng(1).integers(
        0, 255, (256, 256, 3), dtype=np.uint8
    )

    blurred = pp.apply_gaussian_blur(img)
    processed, transform = pp.preprocess_image(img)

    assert blurred.shape == img.shape
    assert blurred.dtype == np.uint8
    assert processed.shape == (
        cfg.PREPROCESS.target_size,
        cfg.PREPROCESS.target_size,
        3,
    )
    assert processed.dtype == np.uint8
    assert len(transform) == 4


def test_blur_reduces_noise():
    img = np.random.default_rng(2).integers(
        0, 255, (64, 64, 3), dtype=np.uint8
    )

    assert np.array_equal(
        pp.apply_gaussian_blur(img, (1, 1)), img
    )

    assert pp.apply_gaussian_blur(img, (5, 5)).std() < img.std()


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
