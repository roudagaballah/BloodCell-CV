import cv2
import numpy as np

import config.params as cfg


def check_image(img : np.ndarray):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ValueError("Expected a BGR uint8 image.")
    
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Expected image shape (H, W, 3).")


def as_boxes(boxes):
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def resize_with_padding(
    img,
    target=None,
    pad=None,
    config=cfg.PREPROCESS,
):
    if target is None:
        target = config.target_size
    if pad is None:
        pad = config.pad_mode
    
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


def transform_boxes(boxes, transform, target=None, config=cfg.PREPROCESS):
    if target is None:
        target = config.target_size
    
    sx, sy, x_off, y_off = transform
    
    boxes = as_boxes(boxes).copy()
    
    boxes[:, [0, 2]] = boxes[:, [0, 2]] * sx + x_off
    boxes[:, [1, 3]] = boxes[:, [1, 3]] * sy + y_off
    
    return np.clip(boxes, 0, target)


def inverse_transform_boxes(boxes, transform, image_width, image_height):
    sx, sy, x_off, y_off = transform
    boxes = as_boxes(boxes).copy()
    
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - x_off) / sx, 0, image_width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - y_off) / sy, 0, image_height)
    
    return boxes


def apply_gaussian_blur(img, kernel=None, config=cfg.PREPROCESS):
    if kernel is None:
        kernel = config.blur_kernel
    check_image(img)
    return cv2.GaussianBlur(img, kernel, 0)


def apply_gamma_correction(img, gamma=1.0):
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


def preprocess_image(img, config=cfg.PREPROCESS):
    resized, transform = resize_with_padding(img)
    
    gamma = apply_gamma_correction(resized, gamma=config.gamma)
    normalized = normalize_color(gamma)
    processed = apply_gaussian_blur(normalized, config=config)
    
    return processed, transform
