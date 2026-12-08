
"""Image preprocessing and training augmentation."""

import cv2
import numpy as np

from config.params import (
    AUG_ALPHA_RANGE,
    AUG_BETA_RANGE,
    AUG_FLIP_PROB,
    AUG_MAX_ROT90,
    AUG_SEED,
    BLUR_KERNEL,
    CLAHE_CLIP,
    CLAHE_GRID,
    PAD_MODE,
    TARGET_SIZE,
)


# ==================================================
# 1. Image and box helpers
# ==================================================

def check_image(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 image.")

    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3).")


def as_boxes(boxes):
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


# ==================================================
# 2. Resize and padding
# ==================================================

def resize_with_padding(img, target=TARGET_SIZE, pad=PAD_MODE):
    check_image(img)

    if pad not in ("background", "black"):
        raise ValueError("Invalid padding mode.")

    h, w = img.shape[:2]

    scale = min(target / w, target / h)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    if pad == "black":
        fill = np.zeros(3)
    else:
        fill = np.percentile(img.reshape(-1, 3), 90, axis=0)

    canvas = np.empty((target, target, 3), dtype=np.uint8)
    canvas[:] = fill.astype(np.uint8)

    x_off = (target - new_w) // 2
    y_off = (target - new_h) // 2

    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized

    transform = (new_w / w, new_h / h, x_off, y_off)

    return canvas, transform


def transform_boxes(boxes, transform, target=TARGET_SIZE):
    sx, sy, x_off, y_off = transform

    boxes = as_boxes(boxes).copy()

    boxes[:, [0, 2]] = boxes[:, [0, 2]] * sx + x_off
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * sy + y_off

    return np.clip(boxes, 0, target)


# ==================================================
# 3. Gaussian Blur and CLAHE
# ==================================================

def apply_gaussian_blur(img, kernel=BLUR_KERNEL):
    check_image(img)
    return cv2.GaussianBlur(img, kernel, 0)


def apply_clahe(img, clip=CLAHE_CLIP, grid=CLAHE_GRID):
    check_image(img)

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    l_ch = clahe.apply(l_ch)

    result = cv2.merge((l_ch, a_ch, b_ch))

    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


# ==================================================
# 4. Data Augmentation
# ==================================================

def make_rng(seed=AUG_SEED):
    return np.random.default_rng(seed)


def flip_h(img, boxes):
    w = img.shape[1]
    boxes = as_boxes(boxes).copy()

    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

    return img[:, ::-1].copy(), boxes


def flip_v(img, boxes):
    h = img.shape[0]
    boxes = as_boxes(boxes).copy()

    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]

    return img[::-1].copy(), boxes


def rotate90_cw(img, boxes):
    if img.shape[0] != img.shape[1]:
        raise ValueError("Image must be square.")

    size = img.shape[0]
    boxes = as_boxes(boxes)

    rotated_boxes = np.stack([
        size - boxes[:, 3],
        boxes[:, 0],
        size - boxes[:, 1],
        boxes[:, 2]
    ], axis=1)

    rotated_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

    return rotated_img, rotated_boxes


def adjust_brightness_contrast(img, alpha=1.0, beta=0.0):
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def augment(img, boxes, rng=None):
    check_image(img)

    if rng is None:
        rng = make_rng()

    boxes = as_boxes(boxes)

    if rng.random() < AUG_FLIP_PROB:
        img, boxes = flip_h(img, boxes)

    if rng.random() < AUG_FLIP_PROB:
        img, boxes = flip_v(img, boxes)

    rotations = int(rng.integers(0, AUG_MAX_ROT90 + 1))

    for _ in range(rotations):
        img, boxes = rotate90_cw(img, boxes)

    alpha = rng.uniform(*AUG_ALPHA_RANGE)
    beta = rng.uniform(*AUG_BETA_RANGE)

    img = adjust_brightness_contrast(img, alpha, beta)

    return img, boxes


# ==================================================
# 5. Full Preprocessing Pipeline
# ==================================================

def preprocess_image(img, return_stages=False):
    resized, transform = resize_with_padding(img)

    blurred = apply_gaussian_blur(resized)
    processed = apply_clahe(blurred)

    if return_stages:
        stages = {
            "resized": resized,
            "blurred": blurred
        }

        return processed, transform, stages

    return processed, transform


def preprocess_sample(img, boxes=None, train=False, rng=None):
    if boxes is None:
        boxes = np.zeros((0, 4))

    resized, transform = resize_with_padding(img)
    boxes = transform_boxes(boxes, transform)

    if train:
        resized, boxes = augment(resized, boxes, rng)

    blurred = apply_gaussian_blur(resized)
    processed = apply_clahe(blurred)

    return processed, boxes
