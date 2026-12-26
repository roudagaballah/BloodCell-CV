# Architecture

## Goal

Detect and classify white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images, then expose the result through CLI tools and a Streamlit application.

This version uses a **traditional computer-vision pipeline**:

```text
preprocess -> candidate detection -> hand-crafted features -> classifier -> post-processing
```

There is no YOLO or deep detector in the active design. The active pipeline also does not use CLAHE, data augmentation, HOG features, or watershed segmentation.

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
       └──> ground-truth labels ──> IoU matching ──> assign class / Background / ignore
                                                                 │
                                                                 v
                                               data/processed/train_features.csv
                                               data/processed/val_features.csv
                                               data/processed/test_features.csv
```

For each split, the same deterministic preprocessing and candidate-detection parameters are used. Ground-truth boxes are converted from normalized `(cx, cy, w, h)` to pixel corner boxes `(x1, y1, x2, y2)` and transformed with the same resize/padding transform as the image.

Matching uses the highest IoU ground-truth box for each candidate:

- highest IoU `>= DATASET_BUILD.match_iou` (`0.5`): assign that box's class;
- highest IoU `< DATASET_BUILD.ignore_iou` (`0.3`): assign `Background`;
- otherwise (`0.3 <= IoU < 0.5`): ignore the candidate (not written to the CSV).

Candidates whose mask crop has no valid external contour are also skipped. The resulting CSVs contain 8 metadata columns plus the 27 feature columns from `feature_columns()`; see [`FEATURE_SCHEMA.md`](FEATURE_SCHEMA.md).

## Training flow

```text
data/processed/train_features.csv
             |
             v
   feature columns in canonical order
             |
             v
 classifier (XGBoost default or Random Forest)
 + balanced sample weights
             |
             v
 models/model.joblib
```

Only `train_features.csv` is used to fit the classifier. No scaler or separate scaler artifact is used. `val_features.csv` can be evaluated with `scripts/evaluate.py --split val`; the test split is reserved for the final report and is not used for model selection.

## Inference flow

```text
       original image
             |
             v
 resize with padding (256x256) -> gamma correction -> color normalization -> Gaussian blur
             |
             v
 adaptive thresholding -> closing/opening morphology -> hole filling -> connected components
             |
             v
 feature extraction (27 features per candidate)
             |
             v
 classifier -> predicted class + max probability
             |
             v
 drop Background -> confidence filter -> class-aware NMS -> inverse box transform
             |
             v
 DetectionDetails: processed image, mask, candidate boxes, detections, background/duplicate counts
             |
             v
 annotated image + per-class counts + confidence table
```

The classifier may predict `Background`; those candidates are dropped before display. Post-processing sorts detections by confidence, filters by `confidence_threshold` (default `0.0`), and suppresses same-class boxes with IoU greater than `iou_threshold` (default `0.3`). Boxes are mapped back to original-image coordinates and boxes smaller than 1 px are dropped. Touching cells are not split before classification.

`scripts/predict.py`, `scripts/evaluate.py --detection`, and the Streamlit GUI all use `src.detector.BloodCellDetector` for this pass. `detect_with_details()` returns the intermediate processed image, mask, candidate boxes, detections, and background/duplicate counts needed by the GUI. The GUI injects the already-loaded model into the detector; it does not duplicate preprocessing, candidate detection, or feature extraction.

## Evaluation flow

```text
classification:                          detection (optional --detection):
{split}_features.csv + model.joblib      raw split images + labels + detector
             |                                         |
             v                                         v
 model.predict()                          BloodCellDetector.detect()
             |                                         |
             v                                         v
 accuracy, P/R/F1, macro/weighted,       IoU matching at 0.5, AP per class,
 confusion matrix                         mAP, mean IoU, TP/FP/FN
             \                                         /
              \                                       /
               v                                     v
             data/processed/metrics.json (test) or metrics_{split}.json
```

Detection metrics cover the displayable cell classes (`WBC`, `RBC`, `Platelet`) and exclude `Background`. The default output filename is `metrics.json` for `test` and `metrics_{split}.json` for other splits; `--output` overrides it. The GUI and PDF report read performance metadata from `metrics.json` only when it has `"split": "test"`.

The test split is used once for the final report and never for hyperparameter tuning.

## Components

| Path | Responsibility |
|---|---|
| `config/paths.py` | Filesystem paths only |
| `config/params.py` | Classes, model parameters, preprocessing/detection/feature/evaluation thresholds |
| `src/data.py` | Split image discovery, label parsing, pixel-box conversion |
| `src/preprocess.py` | Resize with padding, gamma correction, color normalization, Gaussian blur, box transforms |
| `src/candidate_detection.py` | Adaptive thresholding, morphology, hole filling, connected-component candidate extraction |
| `src/features_extraction.py` | Geometric, GLCM, LBP, and color features; canonical column order |
| `src/detector.py` | Shared inference, `DetectionDetails`, artifact loading, confidence/class-aware NMS |
| `src/evaluation.py` | IoU matching, candidate labeling, classification metrics, AP/mAP |
| `src/visualization.py` | Detection drawing helper with confidence/NMS filtering |
| `scripts/build_features.py` | Build the three feature CSVs from raw images and labels |
| `scripts/train_model.py` | Train one XGBoost or Random Forest model and save `models/model.joblib` |
| `scripts/evaluate.py` | Evaluate classification and optional detection metrics; write metrics JSON |
| `scripts/predict.py` | Single-image inference CLI and optional annotated output |
| `main.py` | Streamlit entry point (run from project root) |
| `.streamlit/config.toml` | Streamlit theme and server configuration |
| `gui/core/bootstrap.py` | Locate project root and put `src`/`config` on `sys.path` |
| `gui/core/model.py` | Load/validate `models/model.joblib` and read test metrics metadata |
| `gui/core/pipeline.py` | Bridge `BloodCellDetector` details to the UI's `Analysis` model |
| `gui/core/imaging.py`, `gui/core/palette.py` | GUI image decoding/drawing helpers and palette/labels |
| `gui/views/` | Home, how it works, analysis, results, reports, and about pages |
| `gui/ui/`, `gui/reporting/` | Shared UI components/theme and PDF report builder |
| `tests/`, `gui/tests/` | Unit and GUI integration tests |

Implementation ownership and order are defined in [`docs/PLAN.md`](PLAN.md).

## Invariants

- Class order in `config/params.py` must match `data/raw/TXL-PBC/classes.txt`.
- Preprocessing and candidate-detection settings must be identical in feature building and inference.
- Ground-truth boxes must be transformed with the image; never resize only one of them.
- Feature columns must follow `feature_columns()` order in training and inference.
- Generated CSVs, metrics, and joblib artifacts are not committed.
- Keep UI code in `gui/` and CLI drawing helpers in `src/visualization.py`; the GUI delegates inference to `src.detector.BloodCellDetector` rather than duplicating the pipeline.
- Keep the single model artifact at `models/model.joblib`; GUI code validates its feature columns and class IDs before use.
