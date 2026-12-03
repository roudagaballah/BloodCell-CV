# Architecture

## Goal

Detect and classify white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images, then expose the result through a Streamlit application.

This is a **single-stage YOLO detection** project. YOLO performs localization and classification together, so there is no separate classical-CV segmentation or feature-extraction stage.

## Class definition

| ID | Class | Notes |
|---:|---|---|
| 0 | WBC | All white-blood-cell subtypes are grouped together |
| 1 | RBC | Most frequent class |
| 2 | Platelet | Rare and small |

Background is implicit in YOLO and is not a training class.

The source of truth for class order is [`config/data.yaml`](../config/data.yaml); it must match [`config/config.py`](../config/config.py).

## Data flow at inference

```text
Camera image / uploaded image
        |
        v
EXIF orientation + RGB conversion
        |
        v
YOLO preprocessing (letterbox resize + normalization)
        |
        v
YOLO model (models/best.pt)
        |
        v
Non-maximum suppression
        |
        v
Confidence/class filtering
        |
        v
Annotated image + per-class counts + confidence table
```

For large phone photographs, a tiled inference path will split the image into overlapping tiles, run detection per tile, and merge the boxes with class-aware NMS. This is required because resizing a full-resolution photo to 640 px would make platelets too small to detect.

## Training flow

```text
config/data.yaml
        |
        v
Ultralytics training
  - pretrained YOLO11 checkpoint
  - internal resizing, normalization, and augmentation
        |
        v
runs/detect/<run>/weights/best.pt
        |
        v
models/best.pt
```

The dataset itself is not committed. Training outputs are written to `runs/` and ignored by Git.

## Components

| Path | Responsibility |
|---|---|
| `config/config.py` | Paths, class names, colors, thresholds |
| `config/data.yaml` | Ultralytics dataset definition |
| `src/data_utils.py` | Dataset validation, label parsing, statistics |
| `src/preprocessing.py` | Image loading, quality checks, tiling |
| `src/yolo.py` | Model loading, detection, tiled detection, NMS |
| `src/evaluation.py` | Metrics and per-source reporting |
| `app/app.py` | Streamlit entry point |
| `scripts/validate_data.py` | Dataset validation CLI |
| `scripts/train.py` | Reproducible training entry point |
| `scripts/evaluate.py` | Test-set evaluation entry point |
| `scripts/predict.py` | Single-image prediction CLI |

All modules are currently scaffolds with class/function signatures and `pass` bodies. Ownership and implementation order are defined in [`docs/PLAN.md`](PLAN.md).