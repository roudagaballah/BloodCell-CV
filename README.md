# BloodCell-CV

Detection and classification of white blood cells (WBC), red blood cells (RBC), and platelets in peripheral-blood smear images using a traditional computer-vision pipeline.

> **Disclaimer:** This project is for education and research only. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Overview

The project uses a **feature-based classical computer-vision pipeline**. It detects cell candidates with image processing, describes each candidate with hand-crafted features, and classifies it with a scikit-learn-style classifier (XGBoost or Random Forest). The earlier YOLO design is no longer part of the active pipeline.

High-level flow:

```text
image
  -> preprocessing (aspect-preserving resize with padding, gamma correction, color normalization, Gaussian blur)
  -> candidate detection (adaptive thresholding, morphology, hole filling, connected components)
  -> feature extraction (geometry, GLCM/LBP texture, color statistics)
  -> classifier (WBC, RBC, Platelet, Background)
  -> post-processing (drop Background, confidence filter, class-aware NMS)
  -> annotated image + counts + metrics
```

The repository contains the complete pipeline: feature building, model training, evaluation, single-image prediction, and the Streamlit GUI in `gui/`.

## Classes

| Label ID | Class | Notes |
|---:|---|---|
| 0 | WBC | All white-blood-cell subtypes are grouped together |
| 1 | RBC | Most frequent class |
| 2 | Platelet | Also abbreviated as PLT |
| 3 | Background | Model-only class for candidates that do not match a ground-truth box |

The annotation IDs `0`, `1`, and `2` must stay aligned with [`data/raw/TXL-PBC/classes.txt`](data/raw/TXL-PBC/classes.txt). `Background` is not annotated in the dataset; it is created during feature building:

- best IoU with a ground-truth box `>= 0.5`: the candidate gets that box's class;
- best IoU `< 0.3`: the candidate is labeled `Background`;
- best IoU in `[0.3, 0.5)`: the candidate is ignored and not written to the feature CSV.

## Dataset

The project uses the **TXL-PBC** dataset, a merged blood-cell dataset built from BCCD, BCDD, PBC, and Raabin-WBC.

| Split | Images | Boxes | WBC | RBC | Platelet |
|---|---:|---:|---:|---:|---:|
| train | 882 | 12,510 | 908 | 11,220 | 382 |
| val | 252 | 3,752 | 257 | 3,383 | 112 |
| test | 126 | 1,881 | 133 | 1,699 | 49 |
| **Total** | **1,260** | **18,143** | **1,298** | **16,302** | **543** |

Key characteristics:

- The dataset is imbalanced: RBCs make up about 90% of all boxes, while platelets are about 3%.
- Platelets are small (median box side about 33 px at native resolution) and appear in only 343 images.
- The four source datasets have different resolutions and staining/color characteristics. `metadata_file.xlsx` records the source dataset for each image.
- Annotations are not exhaustive: small, blurred, overlapping, or edge cells may be unlabeled. The UI should not claim to detect every cell in an image.

See [`docs/DATA_CARD.md`](docs/DATA_CARD.md) for dataset details and limitations.

The dataset is not committed to Git. Place it here:

```text
data/raw/TXL-PBC/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── classes.txt
├── metadata_file.xlsx
├── BCCD_selection.xlsx
└── manual_annotation_protocol.pdf
```

Annotations use the YOLO text format (`class cx cy w h`, normalized to the image size). The pipeline converts these boxes to pixel coordinates for IoU matching and transforms them with the same resize/padding transform as the image.

## Pipeline

### 1. Preprocessing

Implemented in `src/preprocess.py`:

1. Resize images with aspect ratio preserved so the long side fits 256 px, then center on a 256×256 canvas. The default `background` padding fills the canvas with the 90th percentile color of each channel (a `black` padding mode is also supported).
2. Apply gamma correction (default `gamma=1.2`).
3. Normalize each BGR channel to a target mean and standard deviation (`127.5` and `64.0`).
4. Apply a Gaussian blur (default `3×3` kernel).

CLAHE and data augmentation are not part of the active preprocessing pipeline.

### 2. Candidate detection

Implemented in `src/candidate_detection.py`:

1. Convert the preprocessed image to grayscale and apply Gaussian adaptive thresholding (`block_size=61`, `C=6`), then invert the mask.
2. Refine the mask with morphological closing (`5×5` ellipse) followed by opening (`3×3` ellipse), one iteration each.
3. Fill holes in the mask.
4. Extract 8-connected components and keep regions with area at least `80` pixels.

Candidate boxes are returned in the 256×256 processed-image coordinate space. Touching cells can still merge into one component; watershed segmentation is not part of the active pipeline. Non-maximum suppression runs later, after classification, in `src/detector.py`.

### 3. Feature extraction

Implemented in `src/features_extraction.py`. Each candidate produces 27 features:

1. **Geometric (6):** `Area`, `Perimeter`, `Circularity`, `Aspect_Ratio`, `Solidity`, `Extent`, derived from the largest external contour in the candidate's mask crop.
2. **GLCM texture (5):** `GLCM_Contrast`, `GLCM_Dissimilarity`, `GLCM_Homogeneity`, `GLCM_Energy`, `GLCM_Correlation`, computed on the grayscale candidate crop with 256 levels, distance 1, and four angles, then averaged.
3. **LBP texture (10):** normalized 10-bin histogram (`LBP_0`–`LBP_9`) using uniform LBP with 8 points and radius 1.
4. **Color (6):** `Red_Mean`, `Red_Std`, `Green_Mean`, `Green_Std`, `Blue_Mean`, `Blue_Std` from the candidate crop.

HOG features are not part of the current feature set. Exact definitions and column order are in [`docs/FEATURE_SCHEMA.md`](docs/FEATURE_SCHEMA.md).

### 4. Training-set labeling

For each split image, candidates are matched to ground-truth boxes by IoU:

```text
image ──> preprocessing ──> candidate detection ──> feature extraction
   │                               │
   └──> ground-truth labels ──> IoU matching ──> assign class / Background / ignore
                                                   │
                                                   └──> data/processed/{split}_features.csv
```

Each feature CSV has 8 metadata columns (`image_id`, `candidate_x`, `candidate_y`, `candidate_width`, `candidate_height`, `matched_iou`, `class_id`, `class_name`) followed by the 27 feature columns. Candidates whose mask crop has no valid external contour are skipped.

### 5. Model training

Implemented in `scripts/train_model.py`:

1. Load feature columns in canonical order and `class_id` from `data/processed/train_features.csv`.
2. Train `xgboost` (default) or `random_forest`; both use class-balanced sample weights by default (`MODEL_TRAINING.balance_classes`).
3. Save a single artifact at `models/model.joblib`. No scaler artifact is used.

`val_features.csv` is available for validation checks via `scripts/evaluate.py --split val`; the test split is reserved for the final evaluation.

### 6. Evaluation

Implemented in `scripts/evaluate.py` and `src/evaluation.py`:

- **Classification:** accuracy, per-class precision/recall/F1/support, macro/weighted averages, and confusion matrix on the selected split's feature CSV.
- **Detection (optional, `--detection`):** runs `BloodCellDetector` over the split's raw images, matches detections to ground-truth boxes at IoU `0.5` (configurable with `--iou-threshold`), and reports AP per cell class, mAP, mean IoU, and per-class precision/recall/F1/TP/FP/FN. Detection metrics exclude `Background`.
- The default output is `data/processed/metrics.json` for the test split and `data/processed/metrics_{split}.json` for other splits; use `--output` to override.

Current test results are documented in [`docs/RESULTS.md`](docs/RESULTS.md).

## Technologies

- Python
- OpenCV
- scikit-image
- scikit-learn
- XGBoost
- NumPy / pandas
- joblib
- Streamlit / Altair / ReportLab (GUI and PDF reports)
- Matplotlib (notebooks)

## Project structure

```text
BloodCell-CV/
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── TXL-PBC/
│   │       ├── images/{train,val,test}/
│   │       ├── labels/{train,val,test}/
│   │       ├── classes.txt
│   │       ├── manual_annotation_protocol.pdf
│   │       ├── metadata_file.xlsx
│   │       └── BCCD_selection.xlsx
│   └── processed/
│       └── .gitkeep              # feature CSVs + metrics.json are generated
├── models/
│   └── .gitkeep                  # model.joblib is generated
├── config/
│   ├── __init__.py
│   ├── paths.py                  # filesystem paths only
│   └── params.py                 # classes, model parameters, threshold dataclasses
├── src/
│   ├── __init__.py
│   ├── data.py                   # load images + parse label files
│   ├── preprocess.py             # resize with padding, gamma, color normalization, Gaussian blur
│   ├── candidate_detection.py    # adaptive threshold, morphology, hole filling, connected components
│   ├── features_extraction.py    # geometric, GLCM, LBP, color features
│   ├── detector.py               # shared inference, details, artifact loading, post-processing
│   ├── evaluation.py             # classification + IoU/AP/mAP metrics
│   └── visualization.py          # detection drawing helper
├── scripts/
│   ├── build_features.py         # raw data -> train/val/test feature CSVs
│   ├── train_model.py            # train_features.csv -> models/model.joblib
│   ├── evaluate.py               # classification + optional detection metrics
│   └── predict.py                # single-image inference CLI
├── gui/
│   ├── core/                     # bootstrap, model, pipeline adapter, imaging, palette
│   ├── views/                    # Home, How it works, Image Analysis, Results, Reports, About
│   ├── ui/                       # shared components and theme
│   ├── reporting/                # PDF report
│   ├── tests/                    # GUI tests
│   └── assets/                   # fonts, styles and home-page animation
├── .streamlit/
│   └── config.toml               # Streamlit theme and server config
├── main.py                       # Streamlit entry point
├── tests/                        # unit and integration tests
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Preprocessing .ipynb    # filename contains a space
│   ├── 03_Candidate_Detection.ipynb
│   ├── 04_Feature_Extraction.ipynb
│   ├── 05_Training_and_Evaluation.ipynb
│   └── segmentaion.ipynb         # early segmentation prototype
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATA_CARD.md
│   ├── FEATURE_SCHEMA.md
│   ├── PLAN.md
│   └── RESULTS.md
├── BloodCell-CV.txt              # project notes and workflow summary
├── .gitignore
├── requirements.txt
└── README.md
```

`data/processed/*.csv`, `data/processed/metrics*.json`, and `models/model.joblib` are generated artifacts. They are created by the scripts and are ignored by Git. Do not add placeholder artifact files.

## Setup

The project targets Python 3.11+.

```bash
git clone git@github.com:roudagaballah/BloodCell-CV.git
cd BloodCell-CV

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

The single `requirements.txt` covers the pipeline, Streamlit GUI (including Altair and ReportLab), and test dependencies.

Place the dataset at `data/raw/TXL-PBC/` as shown above.

## Usage

Entry points:

```bash
python scripts/build_features.py
python scripts/train_model.py --model xgboost       # or: --model random_forest
python scripts/evaluate.py --split test --detection  # writes data/processed/metrics.json
python scripts/evaluate.py --split val --detection   # optional: writes metrics_val.json
python scripts/predict.py path/to/image.png --output annotated.png
streamlit run main.py
```

The GUI needs a trained `models/model.joblib`. It reads `data/processed/metrics.json` only when that file has `"split": "test"` to populate its performance section and PDF report.

Expected generated outputs:

| Output | Produced by |
|---|---|
| `data/processed/train_features.csv` | `scripts/build_features.py` |
| `data/processed/val_features.csv` | `scripts/build_features.py` |
| `data/processed/test_features.csv` | `scripts/build_features.py` |
| `models/model.joblib` | `scripts/train_model.py` |
| `data/processed/metrics.json` | `scripts/evaluate.py --split test` (with optional `--detection`) |
| `data/processed/metrics_{split}.json` | `scripts/evaluate.py --split <train\|val>` (or `--output`) |

## GUI

The Streamlit entry point is `main.py` at the project root, and the GUI modules live in `gui/`. `gui/core/bootstrap.py` locates the project root as the parent of `gui/` (or from the `BLOODCELL_PROJECT` environment variable) and puts it on `sys.path`. The GUI delegates preprocessing, candidate detection, feature extraction, classification, and post-processing to `src.detector.BloodCellDetector`; no pipeline logic is duplicated in `gui/`.

Run it from the project root so the Streamlit theme in `.streamlit/config.toml` loads:

```bash
streamlit run main.py
```

The app opens at http://localhost:8501; stop it with Ctrl+C. Later runs only need the virtual environment activated and `streamlit run main.py` from the project root. On Windows PowerShell, activate the environment with:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

## Testing

From the project root:

```bash
python -m pytest gui/tests -q             # GUI tests
python -m pytest tests/ gui/tests/ -q     # full suite
```

GUI tests require a trained `models/model.joblib`. The dataset-parity test in `tests/test_detector.py` is skipped when `data/raw/TXL-PBC/` is not present.

## Notebooks

Notebooks are for exploration and experiments; they are not the source of truth for the pipeline. Some cells are explicitly labeled historical experiments; the current implementation lives in `src/`, `scripts/`, and `config/`.

| Notebook | Owner(s) |
|---|---|
| `notebooks/01_Data_Exploration.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/02_Preprocessing .ipynb` | Eng Sara |
| `notebooks/03_Candidate_Detection.ipynb` | Eng Habiba & Eng Rawda |
| `notebooks/04_Feature_Extraction.ipynb` | Eng Menna & Eng Alaa |
| `notebooks/05_Training_and_Evaluation.ipynb` | Eng Ali & Eng Mohamed |
| `notebooks/segmentaion.ipynb` | Early segmentation prototype |

## Limitations

- The model is trained on microscope images from four public datasets, not on phone photographs. Expect a domain gap for arbitrary real-world images.
- Candidate detection can merge touching cells or miss very small platelets; touching-cell separation (for example watershed) is not implemented in the active pipeline.
- Hand-crafted features may not separate classes as robustly as a deep model.
- Platelets are rare and small; class imbalance is handled with balanced sample weights during training.
- WBC subtypes (neutrophils, lymphocytes, etc.) are not classified; all WBCs share one class.
- Some visible cells are unlabeled in the dataset (small, blurred, overlapping, or edge cells), which limits recall and makes “all cells” an unrealistic claim.
- Candidate-level classifier accuracy includes `Background` candidates and only regions proposed by detection; end-to-end detection metrics are the honest measure of cell finding.
- Per-source evaluation is not currently implemented in `scripts/evaluate.py`; metrics are overall per split.
- This is not a clinical tool.

## Contributors

| Name | Responsibility |
|---|---|
| Eng Sara | Data & Preprocessing |
| Eng Habiba | EDA, Candidate Detection, GUI |
| Eng Rawda | EDA, Candidate Detection, GUI |
| Eng Menna | Feature Extraction |
| Eng Alaa | Feature Extraction |
| Eng Ali | Model Training |
| Eng Mohamed | Evaluation |

All contributors share testing, integration, and documentation.

## Credits

Dataset: TXL-PBC (<https://github.com/lugan113/TXL-PBC_Dataset>). Fonts: Crimson Text and Fira Sans, SIL Open Font License (see `gui/assets/fonts`).

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Dataset card](docs/DATA_CARD.md)
- [Feature schema](docs/FEATURE_SCHEMA.md)
- [Work plan](docs/PLAN.md)
- [Results](docs/RESULTS.md)
