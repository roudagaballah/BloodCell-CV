# Feature Schema

The feature builder (`scripts/build_features.py`) writes one row per retained candidate. The full CSV contains `8` metadata columns followed by the `27` feature columns returned by `src.features_extraction.feature_columns()` (35 columns total). Inference in `src/detector.py` builds the same 27 features in the same order.

## Metadata columns

| Column | Meaning |
| --- | --- |
| `image_id` | Image filename |
| `candidate_x`, `candidate_y` | Top-left candidate box coordinates in the 256×256 preprocessed image |
| `candidate_width`, `candidate_height` | Candidate box width and height in the preprocessed image |
| `matched_iou` | Best IoU between the candidate box and a ground-truth box (`0.0` if none) |
| `class_id` | Model class ID (`0` WBC, `1` RBC, `2` Platelet, `3` Background) |
| `class_name` | Class name (`WBC`, `RBC`, `Platelet`, `Background`) |

Candidates whose best IoU falls in the ignore band (`0.3 <= IoU < 0.5`) are omitted, as are candidates whose mask crop has no external contour.

## Geometric features (6)

All geometric features are derived from the largest external contour in the candidate mask crop (`cv2.findContours(..., RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)`).

| Feature | Definition |
| --- | --- |
| `Area` | `cv2.contourArea(contour)`, in contour-area units |
| `Perimeter` | `cv2.arcLength(contour, True)` |
| `Circularity` | `4 * pi * Area / Perimeter^2`; `0.0` when perimeter is zero |
| `Aspect_Ratio` | Contour bounding-box width / height; `0.0` when height is zero |
| `Solidity` | Contour area / convex-hull area; `0.0` when hull area is zero |
| `Extent` | Contour area / contour bounding-box area; `0.0` when box area is zero |

The candidate mask-pixel area is not used as `Area`. It remains candidate-detection metadata and is not a geometric feature. A separate `Mask_Area` feature should be added explicitly if pixel count is needed.

Candidates whose mask crop has no external contour are skipped rather than represented by an artificial rectangular contour.

## Texture features (15)

### GLCM (5)

Computed on the grayscale candidate crop (not mask-masked) with `skimage.feature.graycomatrix`:

- levels: `256`
- distances: `(1,)`
- angles: `(0, pi/4, pi/2, 3*pi/4)`
- `symmetric=True`, `normed=True`

Each property is averaged over distances and angles with `graycoprops(...).mean()`.

| Feature | GLCM property |
| --- | --- |
| `GLCM_Contrast` | contrast |
| `GLCM_Dissimilarity` | dissimilarity |
| `GLCM_Homogeneity` | homogeneity |
| `GLCM_Energy` | energy |
| `GLCM_Correlation` | correlation |

### LBP (10)

Computed on the grayscale candidate crop (not mask-masked) with `skimage.feature.local_binary_pattern`:

- `P = 8` points
- `R = 1.0`
- `method = "uniform"`
- normalized histogram over `P + 2 = 10` bins

| Features | Meaning |
| --- | --- |
| `LBP_0` … `LBP_9` | Normalized histogram bin values |

## Color features (6)

Computed over the candidate crop from the preprocessed BGR image (not mask-masked). OpenCV channel order is BGR; the feature names use RGB channel names.

| Feature | Definition |
| --- | --- |
| `Red_Mean`, `Red_Std` | Mean and standard deviation of the red channel |
| `Green_Mean`, `Green_Std` | Mean and standard deviation of the green channel |
| `Blue_Mean`, `Blue_Std` | Mean and standard deviation of the blue channel |

## Canonical column order

`feature_columns()` returns, in order:

```text
Area, Perimeter, Circularity, Aspect_Ratio, Solidity, Extent,
GLCM_Contrast, GLCM_Dissimilarity, GLCM_Homogeneity, GLCM_Energy, GLCM_Correlation,
LBP_0, LBP_1, LBP_2, LBP_3, LBP_4, LBP_5, LBP_6, LBP_7, LBP_8, LBP_9,
Red_Mean, Red_Std, Green_Mean, Green_Std, Blue_Mean, Blue_Std
```

Feature values are converted to `float`; non-finite values are replaced with `0.0` when building rows in `scripts/build_features.py` and `src/detector.py`. HOG features are not part of the current schema; they were explored earlier and excluded from the active pipeline.
