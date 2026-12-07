# Architecture

## Goal

Detect and classify white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images, then expose the result through a Streamlit application.

This version uses a **traditional computer-vision pipeline**:

```text
preprocess -> candidate detection -> hand-crafted features -> classifier
```

There is no YOLO or deep detector in the active design.

## Class definition

| ID | Class | Notes |
|---:|---|---|
| 0 | WBC | All white-blood-cell subtypes are grouped together |
| 1 | RBC | Most frequent class |
| 2 | Platelet | Also abbreviated as PLT |
| 3 | Background | Model-only class for unmatched candidates |

Annotation IDs `0`–`2` follow `data/raw/TXL-PBC/classes.txt` and must not be reordered. Background is not present in the annotation files; it is produced during feature building.

The source of truth for filesystem paths is [`config/paths.py`](../config/paths.py); class mappings, model parameters, and thresholds live in [`config/params.py`](../config/params.py).

## Training data flow

```text
training image ──> preprocess ──> candidate detection ──> feature extraction
       │                                                        │
       └──> ground-truth labels ──> IoU matching ──> assign class / Background
                                                                │
                                                                v
                                              data/processed/train_features.csv
                                              data/processed/val_features.csv
                                              data/processed/test_features.csv
```

For each split, the same deterministic preprocessing and candidate-detection parameters are used. Ground-truth boxes are converted from normalized `(cx, cy, w, h)` to pixel `(x, y, w, h)` and scaled if the image was resized.

A candidate is labeled with the class of the ground-truth box with which it has the highest IoU at or above `IOU_MATCH_THRESHOLD`. If no box passes the threshold, the candidate is labeled `Background`.

## Training flow

```text
train_features.csv + val_features.csv
             |
             v
   feature cleaning + scaling
             |
             v
 classifier training / validation tuning
             |
             v
 models/model.joblib + models/scaler.joblib
```

The scaler is persisted so inference applies exactly the same feature transform as training.

## Inference flow

```text
       uploaded image
             |
             v
 resize + denoise + CLAHE
             |
             v
 candidate detection + NMS
             |
             v
 feature extraction
             |
             v
 scaler + classifier
             |
             v
 class / confidence filtering
             |
             v
 annotated image + per-class counts + confidence table
```

The classifier may predict `Background`; those candidates are dropped before display.

## Evaluation flow

```text
test_features.csv + models/model.joblib + models/scaler.joblib
             |
             v
 predictions
             |
             ├──> classification metrics (accuracy, precision, recall, F1)
             └──> detection metrics (IoU, AP per class, mAP, mean IoU)
             |
             v
 data/processed/metrics.json
```

The test split is used once for the final report and never for hyperparameter tuning.

## Components

| Path | Responsibility |
|---|---|
| `config/paths.py` | Filesystem paths only |
| `config/params.py` | Classes, model parameters, preprocessing/feature thresholds |
| `src/data.py` | Image discovery, label parsing, pixel-box conversion, split validation |
| `src/preprocess.py` | Resize, Gaussian blur, CLAHE, augmentation |
| `src/candidate_detection.py` | Segmentation, morphology, contours/components, watershed, NMS |
| `src/features_extraction.py` | Geometric, texture, color, and HOG features |
| `src/detector.py` | End-to-end inference and artifact loading |
| `src/evaluation.py` | IoU matching, classification metrics, AP/mAP |
| `src/visualization.py` | Shared drawing and summary helpers |
| `scripts/build_features.py` | Build the three feature CSVs |
| `scripts/train_model.py` | Train and persist model + scaler |
| `scripts/evaluate.py` | Evaluate on the test split and save metrics |
| `scripts/predict.py` | Single-image CLI |
| `app/main.py` | Streamlit entry point |
| `app/dashboard.py` | Dashboard |
| `app/predict.py` | Inference page |
| `tests/` | Unit tests and fixtures |

All files in `src/` and `scripts/` are currently empty. Implementation ownership and order are defined in [`docs/PLAN.md`](PLAN.md).

## Invariants

- Class order in `config/params.py` must match `data/raw/TXL-PBC/classes.txt`.
- Preprocessing and candidate-detection settings must be identical in feature building and inference.
- Ground-truth boxes must be resized with the image; never resize only one of them.
- The scaler used at training time must be the scaler used at inference time.
- Generated CSVs, metrics, and joblib artifacts are not committed.
- Keep UI code in `app/` and drawing helpers in `src/visualization.py`; keep pipeline logic out of the UI.
