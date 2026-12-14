import cv2
import numpy as np

from config.params import (
    TARGET_SIZE, # Resize
    PAD_MODE,
    
    BLUR_KERNEL, # GaussianBlur
    
    CLAHE_CLIP, # CLAHE
    CLAHE_GRID,
    
    AUG_SEED, # Augmentaion
    AUG_ALPHA_RANGE,
    AUG_BETA_RANGE,
    AUG_FLIP_PROB,
    AUG_MAX_ROT90,
)


# ==================================================
# 1. Image and box helpers
# ==================================================

def check_image(img : np.ndarray):
    """Validates that an image is a three-channel uint8 array.
    
    Args:
        img: Image to validate.
        
    Raises:
        ValueError: If the image is not a uint8 NumPy array or is not in
            ``(height, width, 3)`` BGR format.
    """
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 image.")
    
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3).")


def as_boxes(boxes):
    """Converts bounding boxes to a floating-point array.
    
    Args:
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        
    Returns:
        Array of shape ``(N, 4)`` containing the boxes.
    """
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


# ==================================================
# 2. Resize and padding
# ==================================================

def resize_with_padding(img, target=TARGET_SIZE, pad=PAD_MODE):
    """Resizes an image to fit a square canvas and adds padding.
    
    Args:
        img: BGR uint8 image to resize.
        target: Width and height of the square output canvas.
        pad: Padding mode. Use ``"black"`` or ``"background"``.
        
    Returns:
        A tuple containing the padded image and a transformation tuple
        ``(scale_x, scale_y, x_offset, y_offset)``.
        
    Raises:
        ValueError: If the image is invalid or the padding mode is unsupported.
    """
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
    
    transform = (new_w / w, new_h / h, x_off, y_off) # for box transform (scale, off)
    
    return canvas, transform


def transform_boxes(boxes, transform, target=TARGET_SIZE):
    """Transforms bounding boxes after resize-and-padding.
    
    Args:
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        transform: Tuple ``(scale_x, scale_y, x_offset, y_offset)`` returned
            by :func:`resize_with_padding`.
        target: Maximum coordinate value for the square canvas.
        
    Returns:
        Array of shape ``(N, 4)`` containing clipped pixel-coordinate boxes.
    """
    sx, sy, x_off, y_off = transform
    
    boxes = as_boxes(boxes).copy()
    
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * sx + x_off
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * sy + y_off
    
    return np.clip(boxes, 0, target)


# ==================================================
# 3. Gaussian Blur and CLAHE
# ==================================================

def apply_gaussian_blur(img, kernel=BLUR_KERNEL):
    """Applies Gaussian blur to an image.
    
    Args:
        img: BGR uint8 image.
        kernel: Gaussian kernel size.
        
    Returns:
        The blurred BGR uint8 image.
        
    Raises:
        ValueError: If the image is invalid.
    """
    check_image(img)
    return cv2.GaussianBlur(img, kernel, 0)


def apply_clahe(img, clip=CLAHE_CLIP, grid=CLAHE_GRID):
    """Enhances image contrast using CLAHE on the lightness channel.

    Args:
        img: BGR uint8 image.
        clip: CLAHE contrast-limiting threshold.
        grid: Size of the CLAHE tile grid.

    Returns:
        The contrast-enhanced BGR uint8 image.

    Raises:
        ValueError: If the image is invalid.
    """
    check_image(img)
    
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    l_ch = clahe.apply(l_ch)
    
    result = cv2.merge((l_ch, a_ch, b_ch))
    
    return cv2.cvtColor(result, cv2.COLOR_LAB2BGR)


# ==================================================
# 4. Gamma Correction and Color Normalization
# ==================================================

def apply_gamma_correction(img, gamma=1.0):
    """Adjusts image brightness using gamma correction.

    Args:
        img: BGR uint8 image.
        gamma: Positive gamma value. Values below 1 brighten the image;
            values above 1 darken it.

    Returns:
        The gamma-corrected BGR uint8 image.

    Raises:
        ValueError: If the image is invalid or gamma is not positive.
    """
    check_image(img)

    if not isinstance(gamma, (int, float)) or gamma <= 0:
        raise ValueError("gamma must be a positive number.")

    lookup = np.arange(256, dtype=np.float32) / 255.0
    lookup = np.power(lookup, float(gamma))
    lookup = np.clip(lookup * 255.0, 0, 255).astype(np.uint8)

    return cv2.LUT(img, lookup)


def normalize_color(
    img,
    target_mean=(127.5, 127.5, 127.5),
    target_std=(64.0, 64.0, 64.0),
):
    """Normalizes each BGR channel to a target mean and standard deviation.

    Args:
        img: BGR uint8 image.
        target_mean: Target mean for each BGR channel.
        target_std: Target standard deviation for each BGR channel.

    Returns:
        The normalized BGR uint8 image.

    Raises:
        ValueError: If the image or normalization parameters are invalid.
    """
    check_image(img)

    mean = np.asarray(target_mean, dtype=np.float32)
    std = np.asarray(target_std, dtype=np.float32)

    if mean.shape != (3,) or std.shape != (3,) or np.any(std <= 0):
        raise ValueError("Expected three target means and positive target std values.")

    source = img.astype(np.float32)
    normalized = np.empty_like(source)

    for channel in range(3):
        channel_mean = float(source[..., channel].mean())
        channel_std = float(source[..., channel].std())

        if channel_std > 0:
            normalized[..., channel] = (
                (source[..., channel] - channel_mean)
                * (float(std[channel]) / channel_std)
                + float(mean[channel])
            )
        else:
            normalized[..., channel] = float(mean[channel])

    normalized = np.clip(normalized, 0, 255)
    return np.rint(normalized).astype(np.uint8)


gamma_correction = apply_gamma_correction
color_normalization = normalize_color


# ==================================================
# 5. Data Augmentation
# ==================================================

def make_rng(seed=AUG_SEED):
    """Creates a NumPy random number generator.
    
    Args:
        seed: Seed used to initialize the generator.
        
    Returns:
        A NumPy random number generator.
    """
    return np.random.default_rng(seed)


def flip_h(img, boxes):
    """Flips an image and its boxes horizontally.
    
    Args:
        img: BGR uint8 image.
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        
    Returns:
        A tuple containing the flipped image and transformed boxes.
    """
    w = img.shape[1]
    boxes = as_boxes(boxes).copy()
    
    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    
    return img[:, ::-1].copy(), boxes


def flip_v(img, boxes):
    """Flips an image and its boxes vertically.
    
    Args:
        img: BGR uint8 image.
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        
    Returns:
        A tuple containing the flipped image and transformed boxes.
    """
    h = img.shape[0]
    boxes = as_boxes(boxes).copy()
    
    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
    
    return img[::-1].copy(), boxes


def rotate90_cw(img, boxes):
    """Rotates an image and its boxes 90 degrees clockwise.
    
    Args:
        img: Square BGR uint8 image.
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        
    Returns:
        A tuple containing the rotated image and transformed boxes.
        
    Raises:
        ValueError: If the image is not square.
    """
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
    """Adjusts image brightness and contrast.
    
    Args:
        img: BGR uint8 image.
        alpha: Contrast scale factor.
        beta: Brightness offset.
        
    Returns:
        The adjusted BGR uint8 image.
    """
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def augment(img, boxes, rng=None):
    """Applies randomized geometric and brightness augmentations.
    
    Args:
        img: BGR uint8 image.
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format.
        rng: NumPy random number generator. Uses a seeded generator when
            omitted.
            
    Returns:
        A tuple containing the augmented image and transformed boxes.
        
    Raises:
        ValueError: If the image is invalid or a rotation requires a square
            image.
    """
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
# 6. Full Preprocessing Pipeline
# ==================================================

def preprocess_image(img, return_stages=False):
    """Runs resizing, blurring, and CLAHE preprocessing.
    
    Args:
        img: BGR uint8 image.
        return_stages: Whether to include intermediate resized and blurred
            images.
            
    Returns:
        When ``return_stages`` is false, a tuple containing the processed
        image and resize transform. When true, also returns a dictionary
        with ``"resized"`` and ``"blurred"`` images.
        
    Raises:
        ValueError: If the image is invalid or the padding mode is unsupported.
    """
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
    """Preprocesses an image and updates its bounding boxes.
    
    Args:
        img: BGR uint8 image.
        boxes: Bounding boxes in ``[x1, y1, x2, y2]`` format. If omitted,
            an empty ``(0, 4)`` array is used.
        train: Whether to apply training-time augmentations.
        rng: NumPy random number generator used for augmentation.
        
    Returns:
        A tuple containing the processed image and transformed boxes.
        
    Raises:
        ValueError: If the image is invalid or an augmentation cannot be
            applied.
    """
    if boxes is None:
        boxes = np.zeros((0, 4))
        
    resized, transform = resize_with_padding(img)
    boxes = transform_boxes(boxes, transform)
    
    if train:
        resized, boxes = augment(resized, boxes, rng)
        
    blurred = apply_gaussian_blur(resized)
    processed = apply_clahe(blurred)
    
    return processed, boxes